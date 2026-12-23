//! Stage 0.1–0.3 persistence, local prefetch, and turn-trace recording.

use super::*;

impl SocialEngine {
    /// Stage 0.1: persists the frame's inbound events, applies authorized recalls and edits,
    /// and hydrates recall-safe local `ReplyContext` in one blocking hop.
    /// With `persist_events = false` (replay) nothing is written, while recall-safe reply lookups still run.
    pub(super) async fn persist_inbound_frame(
        &self,
        frame: &EventFrame,
        persist_events: bool,
        as_of_seq: Option<i64>,
        host_now: i64,
    ) -> Result<Stage0Persist, BoxError> {
        let mem = Arc::clone(&self.memory);
        let fw = self.firewall.clone();
        let media_cache = Arc::clone(&self.recent_media_cache);
        let limits = self.effective_content_limits(&frame.scope);
        let frame_clone = frame.clone();
        let stage0 = tokio::task::spawn_blocking(
            move || -> Result<Stage0Persist, Box<dyn std::error::Error + Send + Sync>> {
                let mut seqs = Vec::new();
                let mut edited = Vec::new();
                let mut recalled = std::collections::HashSet::new();
                let mut hydrated_replies = HashMap::new();
                let scope_key = frame_clone.scope.to_key();

                for ev in &frame_clone.events {
                    let eff_tier = fw.resolve_effective_tier(
                        &ev.platform,
                        &ev.actor_id,
                        ev.trust_tier,
                        &ev.scope,
                    );
                    if ev.kind == InboundEventKind::Recall {
                        if let Some(target) = ev.target_event_id.as_deref() {
                            if persist_events {
                                let rec_ts = if ev.ts > 0 { ev.ts } else { host_now };
                                match mem.tombstone_recall(
                                    &frame_clone.scope,
                                    target,
                                    &ev.actor_id,
                                    eff_tier,
                                    rec_ts,
                                ) {
                                    Ok(_) => {
                                        recalled.insert(target.to_string());
                                        media_cache
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner())
                                            .retain(|((sc, eid), _)| {
                                                !(sc == &scope_key && eid == target)
                                            });
                                    }
                                    Err(MemoryError::PolicyViolation(msg)) => {
                                        tracing::warn!(
                                            scope = %frame_clone.scope,
                                            actor = %ev.actor_id,
                                            target = %target,
                                            error = %msg,
                                            "rejected unauthorized recall"
                                        );
                                    }
                                    Err(e) => return Err(Box::new(e)),
                                }
                            } else {
                                recalled.insert(target.to_string());
                            }
                        }
                        continue;
                    }

                    // Resolve & enforce local recall tombstone on quoted replies (both live and replay!).
                    let mut normalized = ev.clone();
                    normalized.trust_tier = eff_tier;
                    if normalized.ts <= 0 {
                        normalized.ts = host_now;
                    }
                    if ev.kind == InboundEventKind::Message
                        && let Some(rid) = ev.reply_to_event_id.as_deref()
                    {
                        match mem.lookup_reply_target_as_of(&frame_clone.scope, rid, as_of_seq)? {
                            ReplyLookup::Recalled => {
                                let rc = ReplyContext {
                                    target_event_id: rid.to_string(),
                                    unavailable_or_recalled: true,
                                    ..Default::default()
                                };
                                normalized.reply_context = Some(rc.clone());
                                hydrated_replies.insert(ev.event_id.clone(), rc);
                            }
                            ReplyLookup::Found {
                                actor_id,
                                actor_name,
                                trust_tier,
                                text_content,
                                attachments,
                                forward_context,
                                is_forwarded,
                                ..
                            } => {
                                let existing_quote = normalized
                                    .reply_context
                                    .as_ref()
                                    .and_then(|r| r.quote_text.clone());
                                let existing_snippet = normalized
                                    .reply_context
                                    .as_ref()
                                    .and_then(|r| r.snippet.clone());
                                let existing_media = normalized
                                    .reply_context
                                    .as_ref()
                                    .map(|r| r.media.clone())
                                    .unwrap_or_default();
                                let (forward_snippet, forward_media) = forward_context
                                    .as_ref()
                                    .map(|fc| {
                                        fc.extract_reply_summary_and_media(
                                            limits.reply_stored_forward_snippet_max_chars,
                                            limits.vision_max_images,
                                        )
                                    })
                                    .unwrap_or((None, Vec::new()));
                                let media = if !existing_media.is_empty() {
                                    existing_media
                                } else {
                                    let mut db_media = attachments;
                                    if !forward_media.is_empty() || forward_snippet.is_some() {
                                        db_media.retain(|a| !ForwardContext::is_preview_stub(a));
                                        db_media.extend(forward_media);
                                    }
                                    db_media
                                };
                                let db_snippet = match (text_content, forward_snippet) {
                                    (Some(t), Some(fs)) if !t.trim().is_empty() => {
                                        Some(compact_snippet(
                                            &format!("{t} {fs}"),
                                            limits.reply_forward_snippet_max_chars,
                                        ))
                                    }
                                    (_, Some(fs)) => Some(fs),
                                    (Some(t), None) => Some(if is_forwarded {
                                        format!("[forwarded] {}", compact_snippet(&t, 220))
                                    } else {
                                        compact_snippet(&t, 240)
                                    }),
                                    (None, None) => None,
                                };
                                let snippet = db_snippet.or(existing_snippet);
                                let rc = ReplyContext {
                                    target_event_id: rid.to_string(),
                                    author_id: Some(actor_id),
                                    author_name: Some(actor_name),
                                    author_tier: Some(trust_tier),
                                    quote_text: existing_quote,
                                    snippet,
                                    is_external: false,
                                    unavailable_or_recalled: false,
                                    media,
                                };
                                normalized.reply_context = Some(rc.clone());
                                hydrated_replies.insert(ev.event_id.clone(), rc);
                            }
                            ReplyLookup::NotFound => {}
                        }
                    }

                    if !persist_events {
                        continue;
                    }
                    if ev.kind == InboundEventKind::Edit
                        && let (Some(target), Some(new_text)) =
                            (ev.target_event_id.as_deref(), ev.text.as_deref())
                        && mem.apply_message_edit(
                            &frame_clone.scope,
                            target,
                            &ev.actor_id,
                            new_text,
                        )?
                    {
                        edited.push(target.to_string());
                        media_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .retain(|((sc, eid), _)| !(sc == &scope_key && eid == target));
                    }
                    let s = mem.append_inbound_event(&normalized, 0.1)?;
                    if ev.kind == InboundEventKind::Message {
                        if eff_tier != TrustTier::Bot {
                            let _ = mem.reset_proactive_unanswered(&scope_key, normalized.ts);
                        }
                        if mem.is_event_recalled(&frame_clone.scope, &ev.event_id)? {
                            recalled.insert(ev.event_id.clone());
                        } else {
                            seqs.push((ev.event_id.clone(), s));
                        }
                    } else if (ev.kind == InboundEventKind::Poke && ev.mentions_bot)
                        || (ev.kind == InboundEventKind::MemberJoin && eff_tier != TrustTier::Bot)
                    {
                        seqs.push((ev.event_id.clone(), s));
                    }
                }
                Ok(Stage0Persist {
                    seqs,
                    edited,
                    recalled,
                    hydrated_replies,
                })
            },
        )
        .await??;
        if persist_events {
            for recalled_id in &stage0.recalled {
                self.events.emit(martin_agent::AgentEvent::EventRecalled {
                    scope: frame.scope.clone(),
                    event_id: recalled_id.clone(),
                });
            }
        }
        Ok(stage0)
    }

    /// Stage 0.3: every local SQLite/disk read the turn needs (injected memory, FTS pre-recall,
    /// raw affect state with per-scope turn counts, reply-to-bot flags) in one blocking hop.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn prefetch_local_context(
        &self,
        scope: &ActiveScope,
        msg_events: &[InboundEvent],
        mounted_knowledge_packs: &[String],
        msg_first_seq_opt: Option<i64>,
        msg_last_seq_opt: Option<i64>,
        as_of_seq: Option<i64>,
        zone3_step_cap: usize,
        active_zone3_anchor_seq: Option<i64>,
        jargon_enabled: bool,
        now_ts: i64,
        rate_now_ts: i64,
    ) -> Result<LocalPrefetch, BoxError> {
        let active_actor_ids: Vec<String> = msg_events.iter().map(|e| e.actor_id.clone()).collect();
        let mut speaker_names: Vec<String> = Vec::new();
        let mut speaker_id_name_pairs: Vec<(String, String)> = Vec::new();
        let mut frame_event_ids: Vec<String> = Vec::with_capacity(msg_events.len());
        let mut query_parts: Vec<&str> = Vec::new();
        for e in msg_events {
            frame_event_ids.push(e.event_id.clone());
            let name = e.actor_name.trim();
            if !name.is_empty() && !speaker_names.iter().any(|s| s == name) {
                speaker_names.push(name.to_string());
            }
            if !speaker_id_name_pairs
                .iter()
                .any(|(id, n)| id == &e.actor_id && n == name)
            {
                speaker_id_name_pairs.push((e.actor_id.clone(), name.to_string()));
            }
            if let Some(t) = e.text.as_deref().filter(|s| !s.trim().is_empty()) {
                query_parts.push(t);
            }
            for att in &e.attachments {
                if matches!(
                    att.kind,
                    AttachmentKind::Voice | AttachmentKind::Audio | AttachmentKind::Link
                ) && let Some(s) = att.summary.as_deref().filter(|s| !s.trim().is_empty())
                {
                    query_parts.push(s);
                }
            }
            if let Some(rc) = e.reply_context.as_ref()
                && !rc.unavailable_or_recalled
                && let Some(q) = rc
                    .quote_text
                    .as_deref()
                    .or(rc.snippet.as_deref())
                    .filter(|s| !s.trim().is_empty())
            {
                query_parts.push(q);
            }
        }
        let query_text = query_parts.join(" ");
        let scope_c = scope.clone();
        let mounted_packs = mounted_knowledge_packs.to_vec();
        let active_sticky_keys: Vec<(String, String)> = if as_of_seq.is_none() {
            let st = self
                .lorebook_sticky_state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.get(&scope.to_key())
                .map(|entries| {
                    entries
                        .iter()
                        .filter(|(_, rem)| *rem > 0)
                        .map(|(k, _)| k.clone())
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let ev_actor_pairs: Vec<(String, String, Option<String>)> = msg_events
            .iter()
            .map(|e| {
                (
                    e.actor_id.clone(),
                    e.actor_name.clone(),
                    e.reply_to_event_id.clone(),
                )
            })
            .collect();
        let mem2 = Arc::clone(&self.memory);
        let prefetch = tokio::task::spawn_blocking(
            move || -> Result<_, Box<dyn std::error::Error + Send + Sync>> {
                let mut extra_mentioned_actor_ids: Vec<String> = Vec::new();
                let mut alias_collisions: Vec<AliasCollisionWarning> = Vec::new();
                if as_of_seq.is_none() && scope_c.is_group() {
                    // Expand active speakers with all known historical aliases (nickname-proof recall)
                    let active_aliases = mem2.load_actor_aliases(&scope_c, &active_actor_ids)?;
                    for aid in &active_actor_ids {
                        if let Some(list) = active_aliases.get(aid) {
                            for alias in list {
                                if !speaker_names.iter().any(|s| s == alias) {
                                    speaker_names.push(alias.clone());
                                }
                            }
                        }
                    }
                    // Third-person alias resolution: if someone asks about an old or current nick,
                    // inject that member's people card + aliases into Zone 4 & expand recall terms!
                    let mentioned = mem2.resolve_mentioned_actors_by_alias(
                        &scope_c,
                        &query_text,
                        &active_actor_ids,
                        3,
                    )?;
                    for (aid, _) in mentioned {
                        extra_mentioned_actor_ids.push(aid);
                    }
                    if !extra_mentioned_actor_ids.is_empty() {
                        let mentioned_aliases =
                            mem2.load_actor_aliases(&scope_c, &extra_mentioned_actor_ids)?;
                        for aid in &extra_mentioned_actor_ids {
                            if let Some(list) = mentioned_aliases.get(aid) {
                                for alias in list {
                                    if !speaker_names.iter().any(|s| s == alias) {
                                        speaker_names.push(alias.clone());
                                    }
                                }
                            }
                        }
                    }
                    // Anti-spoofing collision check: warn if an active speaker's nick matches
                    // another member's known alias in the same scope.
                    alias_collisions =
                        mem2.detect_alias_collisions(&scope_c, &speaker_id_name_pairs)?;
                }

                let injected = mem2.get_injected_context_with_options(
                    &scope_c,
                    as_of_seq,
                    &active_actor_ids,
                    &extra_mentioned_actor_ids,
                    &mounted_packs,
                )?;
                let lorebook_hits = if as_of_seq.is_none() {
                    mem2.match_lorebook_entries(
                        &scope_c,
                        &mounted_packs,
                        &query_text,
                        &active_sticky_keys,
                        2,
                    )
                } else {
                    Vec::new()
                };
                let jargon_hits = if jargon_enabled && scope_c.is_group() && as_of_seq.is_none() {
                    let lore_keys: Vec<(String, String)> =
                        lorebook_hits.iter().map(|lm| lm.key.clone()).collect();
                    let mut covered: std::collections::HashSet<String> =
                        mem2.lorebook_triggers_for_keys(&lore_keys);
                    for lm in &lorebook_hits {
                        let heading_l = lm.hit.heading.trim().to_lowercase();
                        if !heading_l.is_empty() {
                            covered.insert(heading_l.clone());
                            for tok in heading_l.split(|c: char| {
                                c.is_whitespace()
                                    || matches!(
                                        c,
                                        '/' | '、'
                                            | ','
                                            | '，'
                                            | '|'
                                            | ':'
                                            | '：'
                                            | '('
                                            | ')'
                                            | '（'
                                            | '）'
                                    )
                            }) {
                                let t = tok.trim();
                                if t.chars().count() >= 2 {
                                    covered.insert(t.to_string());
                                }
                            }
                        }
                    }
                    mem2.match_scope_jargon(
                        &scope_c,
                        &query_text,
                        &covered,
                        crate::memory::jargon::JARGON_MAX_ZONE4_ITEMS,
                    )
                } else {
                    Vec::new()
                };
                // Consistency Rule 1 (RFC-0005 §2.3): use the exact same active `anchor_seq` as the
                // adaptive Zone 3 window so there is ZERO recall blind spot between cold 24 and warm 60!
                let zone3_start_seq = match active_zone3_anchor_seq {
                    Some(seq) => Some(seq),
                    None => mem2.zone3_window_start_seq(&scope_c, zone3_step_cap, as_of_seq)?,
                };
                let recent_context =
                    mem2.load_recent_context_snippets(&scope_c, msg_first_seq_opt, as_of_seq, 3)?;
                let intraday_seqs: Vec<i64> =
                    injected.intraday_highlights.iter().map(|h| h.seq).collect();
                let mut exclude_people_actor_ids = active_actor_ids.clone();
                for aid in &extra_mentioned_actor_ids {
                    if !exclude_people_actor_ids.contains(aid) {
                        exclude_people_actor_ids.push(aid.clone());
                    }
                }
                // Zone4Prompt filter: deduplicate Zone 2 `INDEX.md`, active + mentioned speaker `people.md`
                // cards, the entire Zone 3 visible transcript window (eliminating Stage 0.1→0.3
                // self-recall echo!), and intraday highlights already injected in Zone 4.
                let fact_seed_actor_ids = exclude_people_actor_ids.clone();
                let recall_filter = RecallFilter {
                    exclude_index_md: true,
                    exclude_people_actor_ids,
                    exclude_events_from_seq: zone3_start_seq,
                    exclude_event_seqs: intraday_seqs,
                    exclude_event_ids: frame_event_ids,
                    mounted_knowledge_packs: mounted_packs,
                    ..Default::default()
                };
                let recall_query = RecallQuery {
                    primary_text: query_text,
                    speaker_names,
                    recent_context,
                    reference_ts: Some(now_ts),
                };
                let pre_recalled = mem2.recall_with_options(
                    &scope_c,
                    &recall_query,
                    &recall_filter,
                    None,
                    as_of_seq,
                    3,
                )?;
                let tempo = mem2.load_room_tempo_as_of(&scope_c, now_ts, as_of_seq)?;
                let latest_seq = match msg_last_seq_opt {
                    Some(s) => s,
                    None => mem2.latest_scope_seq_at(&scope_c, as_of_seq)?,
                };
                // Per-scope turn count isolates Group A's affect decay from Group B's traffic!
                let tempo_turns =
                    mem2.count_scope_messages_between(&scope_c, tempo.updated_seq, latest_seq)?;
                // Deduplicate active stances by `actor_id` preserving raw undecayed state + per-scope turns
                let mut stances: Vec<(String, String, ActorStance, i64)> = Vec::new();
                let mut rtb_flags = Vec::with_capacity(ev_actor_pairs.len());
                for (aid, aname, reply_id) in &ev_actor_pairs {
                    if !stances
                        .iter()
                        .any(|(existing_id, _, _, _)| existing_id == aid)
                        && let Some(st) = mem2.load_actor_stance_as_of(&scope_c, aid, as_of_seq)?
                    {
                        let st_turns = mem2.count_scope_messages_between(
                            &scope_c,
                            st.updated_seq,
                            latest_seq,
                        )?;
                        stances.push((aid.clone(), aname.clone(), st, st_turns));
                    }
                    let is_bot_reply = match reply_id.as_deref() {
                        Some(rid) => mem2.is_reply_to_bot_as_of(&scope_c, rid, as_of_seq)?,
                        None => false,
                    };
                    rtb_flags.push(is_bot_reply);
                }
                let recent_replies = mem2.count_recent_bot_replies_as_of(
                    &scope_c,
                    rate_now_ts - 3 * 60_000,
                    as_of_seq,
                )?;
                let recent_media_captions = mem2
                    .list_recent_media_captions_for_scope(&scope_c.to_key(), as_of_seq, 25, 5)
                    .unwrap_or_default();
                Ok(LocalPrefetch {
                    injected,
                    pre_recalled,
                    recall_query,
                    recall_filter,
                    raw_tempo: tempo,
                    tempo_elapsed_turns: tempo_turns,
                    raw_active_stances: stances,
                    recent_bot_replies: recent_replies,
                    reply_to_bot_flags: rtb_flags,
                    scope_latest_seq: latest_seq,
                    alias_collisions,
                    lorebook_hits,
                    jargon_hits,
                    recent_media_captions,
                    fact_seed_actor_ids,
                })
            },
        )
        .await??;
        Ok(prefetch)
    }

    /// entries by 1 turn and inserts/refreshes any freshly triggered entry with `sticky_turns > 0`.
    pub(super) fn advance_lorebook_sticky_state(
        &self,
        scope: &ActiveScope,
        hits: &[LorebookMatch],
    ) {
        const MAX_STICKY_PER_SCOPE: usize = 3;
        let scope_key = scope.to_key();
        let mut st = self
            .lorebook_sticky_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let has_fresh_sticky = hits
            .iter()
            .any(|h| h.freshly_triggered && h.sticky_turns > 0);
        if !st.contains_key(&scope_key) && !has_fresh_sticky {
            return;
        }
        if st.len() >= MAX_DRIFT_STATE_ENTRIES && !st.contains_key(&scope_key) {
            st.retain(|_, entries| !entries.is_empty());
            if st.len() >= MAX_DRIFT_STATE_ENTRIES
                && let Some(drop_key) = st.keys().next().cloned()
            {
                st.remove(&drop_key);
            }
        }
        let entries = st.entry(scope_key.clone()).or_default();
        for (_, rem) in entries.iter_mut() {
            *rem = rem.saturating_sub(1);
        }
        entries.retain(|(_, rem)| *rem > 0);
        for h in hits {
            if h.freshly_triggered && h.sticky_turns > 0 {
                if let Some((_, rem)) = entries.iter_mut().find(|(k, _)| k == &h.key) {
                    *rem = h.sticky_turns;
                } else {
                    if entries.len() >= MAX_STICKY_PER_SCOPE {
                        entries.remove(0);
                    }
                    entries.push((h.key.clone(), h.sticky_turns));
                }
            }
        }
        if entries.is_empty() {
            st.remove(&scope_key);
        }
    }

    /// Persists a bounded `turn_traces` row off the async worker (best-effort, zero secrets,
    /// atomically scrubbed on recall).
    pub(super) async fn record_turn_trace_best_effort(
        &self,
        rec: crate::memory::store::TurnTraceRecord,
    ) {
        let mem = Arc::clone(&self.memory);
        let res = tokio::task::spawn_blocking(move || mem.insert_turn_trace(&rec)).await;
        if let Ok(Err(e)) = res {
            tracing::debug!(error = %e, "failed to record turn_trace");
        }
    }
}
