use super::*;

impl ScopedMemoryStore {
    /// Idempotent insert: duplicate `(scope, event_id)` redeliveries safely return the existing `seq`.
    /// - Redacts inline `data:` URIs from `payload_json` so multi-MiB Vision base64 never bloats SQLite.
    /// - Atomically applies any authorized pre-insert `recall_tombstones` row in the same transaction so
    ///   a racing Recall arriving before Stage 0.1 never leaves live plaintext or FTS5 entries behind.
    pub fn append_inbound_event(
        &self,
        event: &InboundEvent,
        salience: f64,
    ) -> Result<i64, MemoryError> {
        let mut searchable_parts: Vec<&str> = Vec::new();
        if let Some(t) = event.text.as_deref().filter(|s| !s.trim().is_empty()) {
            searchable_parts.push(t);
        }
        for att in &event.attachments {
            if matches!(
                att.kind,
                AttachmentKind::Voice | AttachmentKind::Audio | AttachmentKind::Link
            ) && let Some(s) = att.summary.as_deref().filter(|s| !s.trim().is_empty())
            {
                searchable_parts.push(s);
            }
        }
        let text_seg = if searchable_parts.is_empty() {
            None
        } else {
            Some(self.segment_text(&searchable_parts.join(" ")))
        };

        // Strip inline base64 `data:` URIs before writing `payload_json` to SQLite;
        // the in-memory `InboundEvent` retains the full `data:` URI for Stage 1 / Stage 2 Vision.
        let sanitized_attachments: Vec<AttachmentRef> = event
            .attachments
            .iter()
            .map(redact_attachment_for_storage)
            .collect();
        let sanitized_reply_context = event.reply_context.as_ref().map(|rc| {
            let mut cloned = rc.clone();
            cloned.media = cloned
                .media
                .iter()
                .map(redact_attachment_for_storage)
                .collect();
            cloned
        });
        let sanitized_forward_context = event.forward_context.as_ref().map(|fc| {
            let mut cloned = fc.clone();
            for item in &mut cloned.items {
                item.attachments = item
                    .attachments
                    .iter()
                    .map(redact_attachment_for_storage)
                    .collect();
            }
            cloned
        });
        let payload = serde_json::json!({
            "mentions_bot": event.mentions_bot,
            "target_event_id": event.target_event_id,
            "attachments": sanitized_attachments,
            "reply_context": sanitized_reply_context,
            "forward_context": sanitized_forward_context,
            "is_forwarded": event.is_forwarded(),
            "media_group_id": event.media_group_id,
        })
        .to_string();

        let scope_key = event.scope.to_key();
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;

        let pre_recalled_at: Option<i64> =
            if event.kind == crate::core::types::InboundEventKind::Message {
                tx.query_row(
                    "SELECT MIN(recalled_at) FROM recall_tombstones
                     WHERE scope = ?1 AND event_id = ?2
                       AND (requester_id = ?3 OR requester_tier IN ('OWNER', 'TRUSTED'))",
                    params![scope_key, event.event_id, event.actor_id],
                    |r| r.get(0),
                )
                .optional()?
                .flatten()
            } else if event.kind == crate::core::types::InboundEventKind::Edit
                && let Some(target_eid) = event.target_event_id.as_deref()
            {
                let target_recalled: Option<i64> = tx
                    .query_row(
                        "SELECT recalled_at FROM events
                         WHERE scope = ?1 AND event_id = ?2 AND recalled_at IS NOT NULL
                         LIMIT 1",
                        params![scope_key, target_eid],
                        |r| r.get(0),
                    )
                    .optional()?
                    .flatten();
                if target_recalled.is_some() {
                    target_recalled
                } else {
                    tx.query_row(
                        "SELECT MIN(recalled_at) FROM recall_tombstones
                         WHERE scope = ?1 AND event_id = ?2
                           AND (requester_id = ?3 OR requester_tier IN ('OWNER', 'TRUSTED'))",
                        params![scope_key, target_eid, event.actor_id],
                        |r| r.get(0),
                    )
                    .optional()?
                    .flatten()
                }
            } else {
                None
            };

        let (stored_text, stored_seg, stored_payload, recalled_at) =
            if let Some(rec_ts) = pre_recalled_at {
                (None, None, "{}".to_string(), Some(rec_ts))
            } else {
                (event.text.as_deref(), text_seg.as_deref(), payload, None)
            };

        let changed = tx.execute(
            "INSERT OR IGNORE INTO events (event_id, ts, platform, scope, channel_id, actor_id, actor_name, trust_tier, event_type, reply_to_id, text_content, text_segmented, payload_json, salience, recalled_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
            params![
                event.event_id,
                event.ts,
                event.platform,
                scope_key,
                event.channel_id,
                event.actor_id,
                event.actor_name,
                event.trust_tier.as_str(),
                event.kind.as_str(),
                event.reply_to_event_id,
                stored_text,
                stored_seg,
                stored_payload,
                salience,
                recalled_at,
            ],
        )?;
        let mut pre_recall_unlink_paths: Vec<String> = Vec::new();
        let seq = if changed > 0 {
            let new_seq = tx.last_insert_rowid();
            if event.kind == crate::core::types::InboundEventKind::Message {
                if pre_recalled_at.is_none() && event.actor_id != "just-martin" {
                    crate::memory::v2_store::upsert_actor_alias_in_conn(
                        &tx,
                        &scope_key,
                        &event.actor_id,
                        &event.actor_name,
                        event.ts,
                    )?;
                }
                if let Some(rec_ts) = pre_recalled_at {
                    redact_worker_tasks_for_event(&tx, &scope_key, &event.event_id, None, rec_ts)?;
                    let _ = super::approvals::cancel_approvals_for_recalled_event_in_tx(
                        &tx,
                        &scope_key,
                        &event.event_id,
                        None,
                        rec_ts,
                    )?;
                    let _ = super::wakeup::cancel_wakeup_jobs_for_recalled_event_in_tx(
                        &tx,
                        &scope_key,
                        &event.event_id,
                        None,
                        rec_ts,
                    )?;
                    let mut art_paths =
                        super::artifacts::delete_artifacts_for_recalled_event_in_tx(
                            &tx,
                            &scope_key,
                            &event.event_id,
                        )?;
                    pre_recall_unlink_paths.append(&mut art_paths);
                    let mut skill_paths =
                        super::skills::purge_skills_and_trajectories_for_recalled_event_in_tx(
                            &tx,
                            &scope_key,
                            &event.event_id,
                        )?;
                    pre_recall_unlink_paths.append(&mut skill_paths);
                    redact_worker_folds_for_event(&tx, &scope_key, &event.event_id, rec_ts)?;
                    redact_reply_quotes_for_event(&tx, &scope_key, &event.event_id, None)?;
                }
                // Consume any matching pre-recall tombstones now that the message row exists in `events`
                tx.execute(
                    "DELETE FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2",
                    params![scope_key, event.event_id],
                )?;
            }
            new_seq
        } else {
            tx.query_row(
                "SELECT seq FROM events WHERE scope = ?1 AND event_id = ?2",
                params![scope_key, event.event_id],
                |r| r.get(0),
            )?
        };
        tx.commit()?;
        for p in pre_recall_unlink_paths {
            let _ = std::fs::remove_file(&p);
        }
        Ok(seq)
    }

    /// Resolves `(scope, actor_id)` for a previously persisted event by `(platform, channel_id, event_id)`,
    /// used by adapters whose platform deletion payloads omit the author snowflake (e.g. Discord DM `MESSAGE_DELETE`
    /// after a process restart).
    pub fn lookup_event_scope_and_actor(
        &self,
        platform: &str,
        channel_id: &str,
        event_id: &str,
    ) -> Result<Option<(ActiveScope, String)>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let row: Option<(String, String)> = conn
            .query_row(
                "SELECT scope, actor_id FROM events
                 WHERE platform = ?1 AND channel_id = ?2 AND event_id = ?3
                 ORDER BY seq DESC LIMIT 1",
                params![platform, channel_id, event_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        match row {
            Some((scope_str, actor_id)) => match ActiveScope::try_from(scope_str) {
                Ok(scope) => Ok(Some((scope, actor_id))),
                Err(_) => Ok(None),
            },
            None => Ok(None),
        }
    }

    pub fn append_bot_reply(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        reply_to_id: Option<&str>,
        text: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        self.append_bot_reply_with_id(scope, channel_id, reply_to_id, None, text, ts)
    }

    /// Persists a delivered bot reply using the real platform `sent_event_id` (falling back to a
    /// synthetic UUID only when the adapter does not return an ID), so quote-replies accurately match `is_reply_to_bot`.
    pub fn append_bot_reply_with_id(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        reply_to_id: Option<&str>,
        sent_event_id: Option<&str>,
        text: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        self.append_internal_event(
            scope,
            channel_id,
            "bot_reply",
            "OWNER",
            reply_to_id,
            sent_event_id,
            text,
            ts,
        )
    }

    /// Persists a follow-up text bubble from a multi-bubble casual turn (`event_type = 'bot_followup'`).
    /// Appears in Zone 3 as `assistant` and matches `is_reply_to_bot`, while NOT double-counting
    /// `count_recent_bot_replies` (1 logical turn = 1 speaking-fatigue increment).
    pub fn append_bot_followup_with_id(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        sent_event_id: Option<&str>,
        text: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        self.append_internal_event(
            scope,
            channel_id,
            "bot_followup",
            "OWNER",
            None,
            sent_event_id,
            text,
            ts,
        )
    }

    /// Persists a read-only message sent by a sibling bot sharing the same platform account
    /// (e.g. Karta link previews observed via OneBot `message_sent`). Deduplicates automatically
    /// against `just-martin`'s own `bot_reply` rows via `(scope, event_id)`, renders in Zone 3 as
    /// an `assistant` turn + supports quote lookup (`is_reply_to_bot`), and does NOT increment
    /// `count_recent_bot_replies` (so sibling link cards never distort speaking fatigue).
    pub fn append_external_self_message(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        sent_event_id: &str,
        text: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        self.append_internal_event(
            scope,
            channel_id,
            "external_self_msg",
            "TRUSTED",
            None,
            Some(sent_event_id),
            text,
            ts,
        )
    }

    /// Persists a delivered bot sticker turn at `TRUSTED` tier (never `OWNER`) formatted as
    /// `<sticker vibe="..."/>` so Zone 3 preserves sticker memory without `[bot_sticker:...]`
    /// self-imitation or untrusted OCR promotion.
    pub fn append_bot_sticker_reply_with_id(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        reply_to_id: Option<&str>,
        sent_event_id: Option<&str>,
        vibe_label: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        let escaped = escape_xml_text(vibe_label.trim());
        let tag = if escaped.is_empty() {
            "<sticker/>".to_string()
        } else {
            format!("<sticker vibe=\"{escaped}\"/>")
        };
        self.append_internal_event(
            scope,
            channel_id,
            "bot_reply",
            "TRUSTED",
            reply_to_id,
            sent_event_id,
            &tag,
            ts,
        )
    }

    /// Persists a delivered scheduled reminder with the requester's tier capped at `TRUSTED`
    /// (NEVER `'OWNER'`, preventing indirect prompt injection via scheduled reminders from gaining Owner trust).
    #[allow(clippy::too_many_arguments)]
    pub fn append_reminder_reply(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        requester_tier: crate::core::types::TrustTier,
        sent_event_id: Option<&str>,
        text: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        let capped = requester_tier.min(crate::core::types::TrustTier::Trusted);
        self.append_internal_event(
            scope,
            channel_id,
            "bot_reply",
            capped.as_str(),
            None,
            sent_event_id,
            text,
            ts,
        )
    }

    /// Persists a compact 1-line artifact placeholder in Zone 3 so large code dumps
    /// from `DELEGATE_ARTIFACT` never pollute VoiceFast's style or blow up KV-Cache.
    pub fn append_bot_artifact_placeholder(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        reply_to_id: Option<&str>,
        compact_summary: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        self.append_bot_artifact_placeholder_with_id(
            scope,
            channel_id,
            reply_to_id,
            None,
            compact_summary,
            ts,
        )
    }

    pub fn append_bot_artifact_placeholder_with_id(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        reply_to_id: Option<&str>,
        sent_event_id: Option<&str>,
        compact_summary: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        let placeholder = format!("[bot_artifact: {compact_summary}]");
        self.append_internal_event(
            scope,
            channel_id,
            "bot_reply",
            "OWNER",
            reply_to_id,
            sent_event_id,
            &placeholder,
            ts,
        )
    }

    /// Persists folded slow-worker conclusion with the requester's `effective_tier` (capped at `TRUSTED`,
    /// NEVER `'OWNER'`). Atomically verifies `reply_to_id` is NOT recalled inside the same SQLite transaction
    /// as the `INSERT` (eliminates recall TOCTOU race completely!).
    pub fn append_worker_fold(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        reply_to_id: Option<&str>,
        requester_tier: crate::core::types::TrustTier,
        folded_summary: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        let sources: Vec<String> = reply_to_id.map(|s| vec![s.to_string()]).unwrap_or_default();
        self.append_worker_fold_with_sources(
            scope,
            channel_id,
            reply_to_id,
            &sources,
            requester_tier,
            folded_summary,
            ts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append_worker_fold_with_sources(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        reply_to_id: Option<&str>,
        source_event_ids: &[String],
        requester_tier: crate::core::types::TrustTier,
        folded_summary: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        let capped = requester_tier.min(crate::core::types::TrustTier::Trusted);
        let event_id = format!("worker_fold-{}", uuid::Uuid::new_v4());
        let scope_key = scope.to_key();
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let mut check_ids: Vec<&str> = source_event_ids.iter().map(String::as_str).collect();
        if let Some(trig) = reply_to_id
            && !check_ids.contains(&trig)
        {
            check_ids.push(trig);
        }
        for eid in &check_ids {
            let recalled: Option<i64> = tx
                .query_row(
                    "SELECT recalled_at FROM events WHERE scope = ?1 AND event_id = ?2",
                    params![scope_key, eid],
                    |r| r.get(0),
                )
                .optional()?
                .flatten();
            if recalled.is_some() {
                return Ok(0);
            }
        }
        let payload_json = serde_json::json!({ "source_event_ids": check_ids }).to_string();
        tx.execute(
            "INSERT INTO events (event_id, ts, platform, scope, channel_id, actor_id, actor_name, trust_tier, event_type, reply_to_id, text_content, text_segmented, payload_json, salience)
             VALUES (?1, ?2, ?3, ?4, ?5, 'just-martin', ?10, ?6, 'worker_fold', ?7, ?8, NULL, ?9, 0.1)",
            params![
                event_id,
                ts,
                scope.platform(),
                scope_key,
                channel_id,
                capped.as_str(),
                reply_to_id,
                folded_summary,
                payload_json,
                self.bot_name(),
            ],
        )?;
        let seq = tx.last_insert_rowid();
        tx.commit()?;
        Ok(seq)
    }

    #[allow(clippy::too_many_arguments)]
    fn append_internal_event(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        event_type: &str,
        trust_tier: &str,
        reply_to_id: Option<&str>,
        explicit_event_id: Option<&str>,
        text: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        let event_id = explicit_event_id
            .filter(|id| !id.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("{event_type}-{}", uuid::Uuid::new_v4()));
        let scope_key = scope.to_key();
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let changed = conn.execute(
            "INSERT OR IGNORE INTO events (event_id, ts, platform, scope, channel_id, actor_id, actor_name, trust_tier, event_type, reply_to_id, text_content, text_segmented, payload_json, salience)
             VALUES (?1, ?2, ?3, ?4, ?5, 'just-martin', ?10, ?6, ?7, ?8, ?9, NULL, '{}', 0.1)",
            params![
                event_id,
                ts,
                scope.platform(),
                scope_key,
                channel_id,
                trust_tier,
                event_type,
                reply_to_id,
                text,
                self.bot_name(),
            ],
        )?;
        if changed > 0 {
            Ok(conn.last_insert_rowid())
        } else {
            let existing: i64 = conn.query_row(
                "SELECT seq FROM events WHERE scope = ?1 AND event_id = ?2",
                params![scope_key, event_id],
                |r| r.get(0),
            )?;
            Ok(existing)
        }
    }

    /// Checks whether `event_id` in `scope` has been tombstoned by a Recall.
    pub fn is_event_recalled(
        &self,
        scope: &ActiveScope,
        event_id: &str,
    ) -> Result<bool, MemoryError> {
        self.with_read_conn(|conn| {
            let recalled: Option<i64> = conn
                .query_row(
                    "SELECT recalled_at FROM events WHERE scope = ?1 AND event_id = ?2",
                    params![scope.to_key(), event_id],
                    |r| r.get(0),
                )
                .optional()?
                .flatten();
            Ok(recalled.is_some())
        })
    }

    pub fn update_event_salience(&self, seq: i64, salience: f64) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "UPDATE events SET salience = MAX(salience, ?1) WHERE seq = ?2",
            params![salience, seq],
        )?;
        Ok(())
    }

    /// Returns the latest `seq` observed in `scope` (or `0` if empty).
    pub fn latest_scope_seq(&self, scope: &ActiveScope) -> Result<i64, MemoryError> {
        self.latest_scope_seq_at(scope, None)
    }

    /// Returns `MAX(seq)` in `scope` bounded by optional `as_of_seq` (never fabricates turns past scope's real max seq).
    pub fn latest_scope_seq_at(
        &self,
        scope: &ActiveScope,
        as_of_seq: Option<i64>,
    ) -> Result<i64, MemoryError> {
        self.with_read_conn(|conn| {
            let cap = as_of_seq.unwrap_or(i64::MAX);
            let seq: i64 = conn.query_row(
                "SELECT COALESCE(MAX(seq), 0) FROM events WHERE scope = ?1 AND seq <= ?2",
                params![scope.to_key(), cap],
                |r| r.get(0),
            )?;
            Ok(seq)
        })
    }

    /// Counts per-scope `'message'` turns strictly between `(after_seq, up_to_seq]` so cross-scope traffic
    /// in Group B NEVER accelerates affect decay in Group A!
    pub fn count_scope_messages_between(
        &self,
        scope: &ActiveScope,
        after_seq: i64,
        up_to_seq: i64,
    ) -> Result<i64, MemoryError> {
        if up_to_seq <= after_seq {
            return Ok(0);
        }
        self.with_read_conn(|conn| {
            let cnt: i64 = conn.query_row(
                "SELECT COUNT(*) FROM events
                 WHERE scope = ?1 AND event_type = 'message' AND seq > ?2 AND seq <= ?3",
                params![scope.to_key(), after_seq, up_to_seq],
                |r| r.get(0),
            )?;
            Ok(cnt.max(0))
        })
    }

    /// Applies an in-place message edit to an existing non-recalled `'message'` event owned by `editor_actor_id`.
    /// - Fires `trg_events_bu` + `trg_events_au` so `events_fts` stays synchronized.
    /// - Clears stale `actor_stance` snippets and Wiki lines citing `ev:<seq>` (under `disk_io_lock -> conn`).
    /// - NEVER resurrects recalled messages.
    pub fn apply_message_edit(
        &self,
        scope: &ActiveScope,
        target_event_id: &str,
        editor_actor_id: &str,
        new_text: &str,
    ) -> Result<bool, MemoryError> {
        let _io_guard = self.disk_io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let text_seg = self.segment_text(new_text);
        let scope_key = scope.to_key();
        let edited_seq: Option<i64> = {
            let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            let tx = conn.transaction()?;
            let target_seq: Option<i64> = tx
                .query_row(
                    "SELECT seq FROM events
                     WHERE scope = ?1
                       AND event_id = ?2
                       AND event_type = 'message'
                       AND actor_id = ?3
                       AND recalled_at IS NULL",
                    params![scope_key, target_event_id, editor_actor_id],
                    |r| r.get(0),
                )
                .optional()?;
            let out = if let Some(seq) = target_seq {
                tx.execute(
                    "UPDATE events SET text_content = ?1, text_segmented = ?2 WHERE seq = ?3",
                    params![new_text, text_seg, seq],
                )?;
                // Invalidate stale stance snippet derived from pre-edit text & refresh quoting snapshots
                tx.execute(
                    "DELETE FROM actor_stance WHERE scope = ?1 AND event_id = ?2",
                    params![scope_key, target_event_id],
                )?;
                tx.execute(
                    "DELETE FROM memory_embeddings WHERE scope = ?1 AND source_kind = 'event' AND source_key = ?2",
                    params![scope_key, seq.to_string()],
                )?;
                let facts_touched = facts::rollback_facts_for_recalled_event_in_tx(
                    &tx,
                    &scope_key,
                    target_event_id,
                    now_epoch_ms(),
                )?;
                if facts_touched > 0 {
                    self.fact_gen.fetch_add(1, Ordering::AcqRel);
                }
                let _ = crate::memory::expressions::scrub_expressions_for_event_in_conn(
                    &tx,
                    &scope_key,
                    target_event_id,
                    now_epoch_ms(),
                )?;
                refresh_reply_quotes_after_edit(&tx, &scope_key, target_event_id, new_text)?;
                Some(seq)
            } else {
                None
            };
            tx.commit()?;
            out
        };

        if let Some(seq) = edited_seq {
            // Scrub any stale Wiki lines citing the pre-edit `ev:<seq>` so edited claims don't linger
            self.scrub_wiki_ev_refs_locked(scope, seq, now_epoch_ms(), "human", false)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Looks up a replied-to event in local SQLite without any network RPCs.
    /// Guarantees a recalled target ALWAYS returns `ReplyLookup::Recalled` so adapter payloads or
    /// `get_msg` caches can never resurrect tombstoned text or media.
    pub fn lookup_reply_target(
        &self,
        scope: &ActiveScope,
        event_id: &str,
    ) -> Result<ReplyLookup, MemoryError> {
        self.lookup_reply_target_as_of(scope, event_id, None)
    }

    pub fn lookup_reply_target_as_of(
        &self,
        scope: &ActiveScope,
        event_id: &str,
        as_of_seq: Option<i64>,
    ) -> Result<ReplyLookup, MemoryError> {
        let scope_key = scope.to_key();
        self.with_read_conn(|conn| {
            struct ReplyRow {
                actor_id: String,
                actor_name: String,
                tier_str: String,
                event_type: String,
                text_content: Option<String>,
                payload_json: String,
                recalled_at: Option<i64>,
            }
            let row: Option<ReplyRow> = conn
                .query_row(
                    "SELECT actor_id, COALESCE(actor_name, actor_id), trust_tier, event_type, text_content, payload_json, recalled_at
                     FROM events WHERE scope = ?1 AND event_id = ?2 AND (?3 IS NULL OR seq <= ?3)",
                    params![scope_key, event_id, as_of_seq],
                    |r| {
                        Ok(ReplyRow {
                            actor_id: r.get(0)?,
                            actor_name: r.get(1)?,
                            tier_str: r.get(2)?,
                            event_type: r.get(3)?,
                            text_content: r.get(4)?,
                            payload_json: r.get(5)?,
                            recalled_at: r.get(6)?,
                        })
                    },
                )
                .optional()?;
            if let Some(ReplyRow {
                actor_id,
                actor_name,
                tier_str,
                event_type,
                text_content,
                payload_json,
                recalled_at,
            }) = row
            {
                if recalled_at.is_some() {
                    return Ok(ReplyLookup::Recalled);
                }
                let (attachments, _, forward_context, is_forwarded) = parse_rich_payload(&payload_json);
                return Ok(ReplyLookup::Found {
                    actor_id,
                    actor_name,
                    trust_tier: parse_trust_tier(&tier_str),
                    event_type,
                    text_content,
                    attachments,
                    forward_context: forward_context.map(Box::new),
                    is_forwarded,
                });
            }
            let pre_recalled: Option<i64> = conn
                .query_row(
                    "SELECT recalled_at FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2 LIMIT 1",
                    params![scope_key, event_id],
                    |r| r.get(0),
                )
                .optional()?;
            if pre_recalled.is_some() {
                Ok(ReplyLookup::Recalled)
            } else {
                Ok(ReplyLookup::NotFound)
            }
        })
    }

    /// Accurately checks whether `reply_to_event_id` actually belongs to `just-martin`
    /// (fixes false positives when group member A quotes group member B).
    pub fn is_reply_to_bot(
        &self,
        scope: &ActiveScope,
        reply_to_event_id: &str,
    ) -> Result<bool, MemoryError> {
        self.is_reply_to_bot_as_of(scope, reply_to_event_id, None)
    }

    pub fn is_reply_to_bot_as_of(
        &self,
        scope: &ActiveScope,
        reply_to_event_id: &str,
        as_of_seq: Option<i64>,
    ) -> Result<bool, MemoryError> {
        self.with_read_conn(|conn| {
            let actor: Option<String> = conn
                .query_row(
                    "SELECT actor_id FROM events WHERE scope = ?1 AND event_id = ?2 AND (?3 IS NULL OR seq <= ?3)",
                    params![scope.to_key(), reply_to_event_id, as_of_seq],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(actor.as_deref() == Some("just-martin"))
        })
    }

    /// Authorized Two-stage Cascade Recall Tombstone (serialized under `disk_io_lock` to prevent Dreaming TOCTOU!):
    /// 1. Restricts target to `event_type IN ('message', 'bot_reply')` and enforces actor ownership OR `Trusted+` authority.
    /// 2. Wipes `events.text_content`/`text_segmented` + sets `recalled_at`, deletes `actor_stance`, wipes `worker_fold`,
    ///    and redacts + **CANCELS** active `QUEUED`/`SCHEDULED`/`RUNNING` `worker_tasks` (never firing `[REDACTED_BY_RECALL]`).
    /// 3. Scrubs current disk `.md` files AND redacts ALL historical `wiki_blobs` snapshots citing `ev:<seq>`.
    pub fn tombstone_recall(
        &self,
        scope: &ActiveScope,
        target_event_id: &str,
        requester_actor_id: &str,
        requester_effective_tier: crate::core::types::TrustTier,
        now_ts: i64,
    ) -> Result<Option<i64>, MemoryError> {
        let _io_guard = self.disk_io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let scope_key = scope.to_key();
        let mut unlink_paths: Vec<String> = Vec::new();
        let target_seq: Option<i64> = {
            let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            let tx = conn.transaction()?;
            let row: Option<(i64, String)> = tx
                .query_row(
                    "SELECT seq, actor_id FROM events
                     WHERE scope = ?1 AND event_id = ?2 AND event_type IN ('message', 'bot_reply', 'bot_followup', 'external_self_msg')",
                    params![scope_key, target_event_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            let seq_out = if let Some((s, owner_actor)) = row {
                let authorized = owner_actor == requester_actor_id
                    || requester_effective_tier >= crate::core::types::TrustTier::Trusted;
                if !authorized {
                    return Err(MemoryError::PolicyViolation(format!(
                        "actor `{requester_actor_id}` ({requester_effective_tier:?}) is not authorized to recall `{target_event_id}`"
                    )));
                }
                tx.execute(
                    "UPDATE events
                     SET text_content = NULL, text_segmented = NULL, payload_json = '{}', recalled_at = ?1
                     WHERE seq = ?2",
                    params![now_ts, s],
                )?;
                // Scrub derived fragments referencing `target_event_id` (both primary & multi-burst sources!)
                // AND cancel any QUEUED/SCHEDULED/RUNNING worker_tasks!
                tx.execute(
                    "DELETE FROM actor_stance WHERE scope = ?1 AND event_id = ?2",
                    params![scope_key, target_event_id],
                )?;
                tx.execute(
                    "DELETE FROM memory_embeddings WHERE scope = ?1 AND source_kind = 'event' AND source_key = ?2",
                    params![scope_key, s.to_string()],
                )?;
                redact_worker_folds_for_event(&tx, &scope_key, target_event_id, now_ts)?;
                redact_worker_tasks_for_event(&tx, &scope_key, target_event_id, None, now_ts)?;
                redact_reply_quotes_for_event(&tx, &scope_key, target_event_id, None)?;
                redact_edit_events_for_event(&tx, &scope_key, target_event_id, None, now_ts)?;
                let jargon_touched = crate::memory::jargon::scrub_jargon_for_event_in_conn(
                    &tx,
                    &scope_key,
                    target_event_id,
                    Some(s),
                )?;
                if jargon_touched > 0 {
                    self.jargon_gen.fetch_add(1, Ordering::AcqRel);
                }
                let facts_touched = facts::rollback_facts_for_recalled_event_in_tx(
                    &tx,
                    &scope_key,
                    target_event_id,
                    now_ts,
                )?;
                if facts_touched > 0 {
                    self.fact_gen.fetch_add(1, Ordering::AcqRel);
                }
                let _ = crate::memory::jargon::scrub_attachment_cache_for_event_in_conn(
                    &tx,
                    &scope_key,
                    target_event_id,
                )?;
                let _ = crate::memory::expressions::scrub_expressions_for_event_in_conn(
                    &tx,
                    &scope_key,
                    target_event_id,
                    now_ts,
                )?;
                let mut media_paths =
                    crate::memory::v2_store::scrub_stickers_and_media_cache_for_event_in_conn(
                        &tx,
                        &scope_key,
                        target_event_id,
                    )?;
                unlink_paths.append(&mut media_paths);
                let mut artifact_paths =
                    super::artifacts::delete_artifacts_for_recalled_event_in_tx(
                        &tx,
                        &scope_key,
                        target_event_id,
                    )?;
                unlink_paths.append(&mut artifact_paths);
                let mut skill_paths =
                    super::skills::purge_skills_and_trajectories_for_recalled_event_in_tx(
                        &tx,
                        &scope_key,
                        target_event_id,
                    )?;
                unlink_paths.append(&mut skill_paths);
                let _ = super::approvals::cancel_approvals_for_recalled_event_in_tx(
                    &tx,
                    &scope_key,
                    target_event_id,
                    None,
                    now_ts,
                )?;
                let _ = super::wakeup::cancel_wakeup_jobs_for_recalled_event_in_tx(
                    &tx,
                    &scope_key,
                    target_event_id,
                    None,
                    now_ts,
                )?;
                tx.execute(
                    "DELETE FROM turn_traces
                     WHERE scope = ?1 AND (
                         primary_event_id = ?2
                         OR trace_id IN (SELECT trace_id FROM turn_trace_sources WHERE scope = ?1 AND event_id = ?2)
                     )",
                    params![scope_key, target_event_id],
                )?;
                tx.execute(
                    "DELETE FROM turn_trace_sources WHERE scope = ?1 AND event_id = ?2",
                    params![scope_key, target_event_id],
                )?;
                tx.execute(
                    "DELETE FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2",
                    params![scope_key, target_event_id],
                )?;
                Some(s)
            } else {
                // Target message has not been committed to `events` yet (pre-startup or racing Recall):
                // persist a pre-insert tombstone AND immediately scrub authorized quote snapshots / worker tasks!
                tx.execute(
                    "INSERT INTO recall_tombstones (scope, event_id, requester_id, requester_tier, recalled_at)
                     VALUES (?1, ?2, ?3, ?4, ?5)
                     ON CONFLICT(scope, event_id, requester_id) DO UPDATE
                       SET requester_tier = excluded.requester_tier,
                           recalled_at = MIN(recalled_at, excluded.recalled_at)",
                    params![
                        scope_key,
                        target_event_id,
                        requester_actor_id,
                        requester_effective_tier.as_str(),
                        now_ts,
                    ],
                )?;
                let requester_filter =
                    if requester_effective_tier >= crate::core::types::TrustTier::Trusted {
                        None
                    } else {
                        Some(requester_actor_id)
                    };
                redact_worker_tasks_for_event(
                    &tx,
                    &scope_key,
                    target_event_id,
                    requester_filter,
                    now_ts,
                )?;
                let _ = super::approvals::cancel_approvals_for_recalled_event_in_tx(
                    &tx,
                    &scope_key,
                    target_event_id,
                    requester_filter,
                    now_ts,
                )?;
                let _ = super::wakeup::cancel_wakeup_jobs_for_recalled_event_in_tx(
                    &tx,
                    &scope_key,
                    target_event_id,
                    requester_filter,
                    now_ts,
                )?;
                let mut artifact_paths =
                    super::artifacts::delete_artifacts_for_recalled_event_in_tx(
                        &tx,
                        &scope_key,
                        target_event_id,
                    )?;
                unlink_paths.append(&mut artifact_paths);
                redact_reply_quotes_for_event(&tx, &scope_key, target_event_id, requester_filter)?;
                redact_edit_events_for_event(
                    &tx,
                    &scope_key,
                    target_event_id,
                    requester_filter,
                    now_ts,
                )?;
                if requester_filter.is_none() {
                    let mut skill_paths =
                        super::skills::purge_skills_and_trajectories_for_recalled_event_in_tx(
                            &tx,
                            &scope_key,
                            target_event_id,
                        )?;
                    unlink_paths.append(&mut skill_paths);
                    redact_worker_folds_for_event(&tx, &scope_key, target_event_id, now_ts)?;
                    let jargon_touched = crate::memory::jargon::scrub_jargon_for_event_in_conn(
                        &tx,
                        &scope_key,
                        target_event_id,
                        None,
                    )?;
                    if jargon_touched > 0 {
                        self.jargon_gen.fetch_add(1, Ordering::AcqRel);
                    }
                    let facts_touched = facts::rollback_facts_for_recalled_event_in_tx(
                        &tx,
                        &scope_key,
                        target_event_id,
                        now_ts,
                    )?;
                    if facts_touched > 0 {
                        self.fact_gen.fetch_add(1, Ordering::AcqRel);
                    }
                    let _ = crate::memory::expressions::scrub_expressions_for_event_in_conn(
                        &tx,
                        &scope_key,
                        target_event_id,
                        now_ts,
                    )?;
                    let _ = crate::memory::jargon::scrub_attachment_cache_for_event_in_conn(
                        &tx,
                        &scope_key,
                        target_event_id,
                    )?;
                    let mut media_paths =
                        crate::memory::v2_store::scrub_stickers_and_media_cache_for_event_in_conn(
                            &tx,
                            &scope_key,
                            target_event_id,
                        )?;
                    unlink_paths.append(&mut media_paths);
                    tx.execute(
                        "DELETE FROM turn_traces
                         WHERE scope = ?1 AND (
                             primary_event_id = ?2
                             OR trace_id IN (SELECT trace_id FROM turn_trace_sources WHERE scope = ?1 AND event_id = ?2)
                         )",
                        params![scope_key, target_event_id],
                    )?;
                    tx.execute(
                        "DELETE FROM turn_trace_sources WHERE scope = ?1 AND event_id = ?2",
                        params![scope_key, target_event_id],
                    )?;
                }
                None
            };
            tx.commit()?;
            seq_out
        };

        // Unlink recalled sticker/media-cache disk files while STILL holding `disk_io_lock`!
        for path in unlink_paths {
            if !path.is_empty() {
                let _ = fs::remove_file(&path);
            }
        }

        if let Some(seq) = target_seq {
            self.scrub_wiki_ev_refs_locked(scope, seq, now_ts, "recall_scrub", true)?;
        }
        Ok(target_seq)
    }

    /// Helper invoked while holding `self.disk_io_lock`: removes lines citing `ev:<seq>` from disk Wiki files,
    /// updates snapshots/chunks, and optionally redacts all historical `wiki_blobs` citing `ev:<seq>`.
    /// For `private/*` scopes, ALSO cascades cleanly into `MemoryScope::OwnerCanonical`!
    fn scrub_wiki_ev_refs_locked(
        &self,
        scope: &ActiveScope,
        seq: i64,
        now_ts: i64,
        snapshot_author: &str,
        redact_historical_blobs: bool,
    ) -> Result<(), MemoryError> {
        let mut target_scopes = vec![scope.as_memory_scope()];
        if self.is_verified_owner_private_scope(scope) {
            target_scopes.push(MemoryScope::OwnerCanonical);
        }
        for target_mem_scope in target_scopes {
            let scope_key = target_mem_scope.to_key();
            let scope_dir = self.scope_dir(&target_mem_scope);
            if scope_dir.exists() {
                for fname in [
                    WikiFilename::Index,
                    WikiFilename::Lore,
                    WikiFilename::Timeline,
                    WikiFilename::People,
                ] {
                    let path = scope_dir.join(fname.as_str());
                    if !path.exists() {
                        continue;
                    }
                    let content = fs::read_to_string(&path)?;
                    let mut touched = false;
                    let mut kept_lines = Vec::new();
                    for line in content.lines() {
                        let refs = extract_ev_refs(line);
                        if refs.contains(&seq) {
                            touched = true;
                            continue;
                        }
                        kept_lines.push(line);
                    }
                    if touched {
                        let cleaned = format!("{}\n", kept_lines.join("\n"));
                        let old_sha = sha256_hex(&content);
                        atomic_write_windows_safe(&path, &cleaned)?;
                        self.invalidate_mtime_cache(&path);
                        let new_sha = sha256_hex(&cleaned);

                        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
                        let tx = conn.transaction()?;
                        if redact_historical_blobs {
                            tx.execute(
                                "UPDATE wiki_blobs SET content = '[REDACTED_BY_RECALL]', redacted_at = ?1 WHERE sha256 = ?2",
                                params![now_ts, old_sha],
                            )?;
                        }
                        let snap_seq = latest_scope_seq(&tx, &target_mem_scope)?;
                        self.record_snapshot_and_chunks_in_tx(
                            &tx,
                            &target_mem_scope,
                            fname,
                            snap_seq,
                            &new_sha,
                            &cleaned,
                            snapshot_author,
                            now_ts,
                        )?;
                        tx.commit()?;
                        self.wiki_dirty_notify.notify_one();
                    }
                }
            }

            if redact_historical_blobs {
                let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
                let tx = conn.transaction()?;
                let candidate_blobs: Vec<(String, String)> = {
                    let mut stmt = tx.prepare(
                        "SELECT DISTINCT b.sha256, b.content
                         FROM wiki_snapshots s
                         JOIN wiki_blobs b ON b.sha256 = s.sha256
                         WHERE s.scope = ?1 AND b.redacted_at IS NULL",
                    )?;
                    stmt.query_map(params![scope_key], |r| Ok((r.get(0)?, r.get(1)?)))?
                        .collect::<Result<Vec<_>, _>>()?
                };
                for (blob_sha, blob_content) in candidate_blobs {
                    if extract_ev_refs(&blob_content).contains(&seq) {
                        tx.execute(
                            "UPDATE wiki_blobs SET content = '[REDACTED_BY_RECALL]', redacted_at = ?1 WHERE sha256 = ?2",
                            params![now_ts, blob_sha],
                        )?;
                    }
                }
                tx.commit()?;
            }
        }
        Ok(())
    }

    /// Chunked Step-Compaction Zone 3 loader (fixes Prefix KV-Cache invalidation, >60-msg blindness, & Anthropic 400):
    /// 1. Anchors FORWARD from the latest `compaction` event, and when events exceed `step_cap` (e.g. 60),
    ///    advances the window start in fixed chunks of `step = step_cap * 2 / 3` (40 events) so the latest
    ///    messages are ALWAYS visible while preserving 40-event Prefix KV-Cache stability (21 -> 60 -> 21 -> 60).
    /// 2. Merges consecutive same-role (`user`) messages into a single turn for cross-provider Anthropic compatibility.
    /// 3. Properly escapes XML entities (`&`, `<`, `>`, `"`) on every message.
    pub fn load_zone3_transcript_turns(
        &self,
        active_scope: &ActiveScope,
        step_cap: usize,
        as_of_seq: Option<i64>,
    ) -> Result<Vec<ChatTurn>, MemoryError> {
        self.load_zone3_transcript_turns_with_tz(active_scope, step_cap, as_of_seq, None)
    }

    pub fn load_zone3_transcript_turns_with_tz(
        &self,
        active_scope: &ActiveScope,
        step_cap: usize,
        as_of_seq: Option<i64>,
        tz_offset_hours: Option<i8>,
    ) -> Result<Vec<ChatTurn>, MemoryError> {
        self.load_zone3_transcript_turns_with_opts(
            active_scope,
            step_cap,
            as_of_seq,
            tz_offset_hours,
            0,
        )
    }

    pub fn load_zone3_transcript_turns_with_opts(
        &self,
        active_scope: &ActiveScope,
        step_cap: usize,
        as_of_seq: Option<i64>,
        tz_offset_hours: Option<i8>,
        time_gap_divider_secs: u64,
    ) -> Result<Vec<ChatTurn>, MemoryError> {
        self.load_zone3_transcript_turns_with_format(
            active_scope,
            step_cap,
            as_of_seq,
            tz_offset_hours,
            time_gap_divider_secs,
            Zone3Format::Xml,
        )
    }

    pub fn load_zone3_transcript_turns_with_format(
        &self,
        active_scope: &ActiveScope,
        step_cap: usize,
        as_of_seq: Option<i64>,
        tz_offset_hours: Option<i8>,
        time_gap_divider_secs: u64,
        format: Zone3Format,
    ) -> Result<Vec<ChatTurn>, MemoryError> {
        self.load_zone3_transcript_turns_from_anchor(
            active_scope,
            step_cap,
            None,
            as_of_seq,
            tz_offset_hours,
            time_gap_divider_secs,
            format,
        )
    }

    /// Loads Zone 3 transcript turns over the WAL read-only pool, optionally anchored at a
    /// frozen warm-cache epoch `(anchor_seq, initial_day_marker)` (RFC-0005 §2.3):
    /// - Always binds `LIMIT warm_step_cap` so warm bursts (turns 25..60) never tail-truncate.
    /// - When the row at `anchor_seq` is recalled mid-burst in `Compact` mode, emits the immutable
    ///   `<day>MM-DD</day>` anchor first so remaining rows keep byte-identical KV-Cache prefixes.
    #[allow(clippy::too_many_arguments)]
    pub fn load_zone3_transcript_turns_from_anchor(
        &self,
        active_scope: &ActiveScope,
        step_cap: usize,
        anchor_override: Option<(i64, Option<&str>)>,
        as_of_seq: Option<i64>,
        tz_offset_hours: Option<i8>,
        time_gap_divider_secs: u64,
        format: Zone3Format,
    ) -> Result<Vec<ChatTurn>, MemoryError> {
        self.with_read_conn(|conn| {
        let max_seq = as_of_seq.unwrap_or(i64::MAX);
        let cap = step_cap.max(1);

        let (window_start_seq, frozen_anchor_day): (i64, Option<&str>) =
            if let Some((override_seq, init_day)) = anchor_override {
                (override_seq.max(0), init_day)
            } else {
                let anchor_seq: i64 = conn
                    .query_row(
                        "SELECT COALESCE(MAX(seq), 0) FROM events
                         WHERE scope = ?1 AND seq <= ?2 AND event_type = 'compaction'",
                        params![active_scope.to_key(), max_seq],
                        |r| r.get(0),
                    )
                    .unwrap_or(0);

                // Compute chunked step window boundary over the IMMUTABLE visible slot stream (including
                // recalled rows, whose `seq` stays permanent in `events`) and resolve an exact anchor `seq`
                // (`window_start_seq`). That way recalling an older out-of-window message NEVER shifts
                // `OFFSET` or invalidates the active Zone 3 Prefix KV-Cache!
                let total_slots: usize = conn
                    .query_row(
                        "SELECT COUNT(*) FROM events
                         WHERE scope = ?1 AND seq >= ?2 AND seq <= ?3
                           AND event_type IN ('message', 'poke', 'member_join', 'bot_reply', 'bot_followup', 'external_self_msg', 'compaction', 'worker_fold')
                           AND (recalled_at IS NOT NULL OR text_content IS NOT NULL OR (event_type = 'message' AND payload_json != '{}' AND payload_json != ''))",
                        params![active_scope.to_key(), anchor_seq, max_seq],
                        |r| r.get::<_, i64>(0),
                    )
                    .unwrap_or(0)
                    .max(0) as usize;

                // Chunked step stride: advances by `step` (e.g. 40 for cap=60, 80 for cap=120) ONLY when
                // `total_slots > cap`, guaranteeing latest messages are NEVER truncated while preserving
                // Prefix KV-Cache stability across the entire stride!
                let step = ((cap * 2) / 3).max(1);
                let bucket_offset = if total_slots > cap {
                    ((total_slots - cap - 1) / step + 1) * step
                } else {
                    0
                };
                let start = if bucket_offset > 0 {
                    conn.query_row(
                        "SELECT seq FROM events
                         WHERE scope = ?1 AND seq >= ?2 AND seq <= ?3
                           AND event_type IN ('message', 'poke', 'member_join', 'bot_reply', 'bot_followup', 'external_self_msg', 'compaction', 'worker_fold')
                           AND (recalled_at IS NOT NULL OR text_content IS NOT NULL OR (event_type = 'message' AND payload_json != '{}' AND payload_json != ''))
                         ORDER BY seq ASC LIMIT 1 OFFSET ?4",
                        params![
                            active_scope.to_key(),
                            anchor_seq,
                            max_seq,
                            bucket_offset as i64
                        ],
                        |r| r.get(0),
                    )
                    .unwrap_or(anchor_seq)
                } else {
                    anchor_seq
                };
                (start, None)
            };

        let mut stmt = conn.prepare(
            "SELECT e.seq, e.event_type, COALESCE(e.actor_name, e.actor_id), e.actor_id, e.trust_tier, e.event_id, e.platform, e.reply_to_id, e.text_content, e.payload_json,
                    CASE WHEN e.reply_to_id IS NOT NULL AND (
                        EXISTS(SELECT 1 FROM events r WHERE r.scope = e.scope AND r.event_id = e.reply_to_id AND r.recalled_at IS NOT NULL)
                        OR EXISTS(SELECT 1 FROM recall_tombstones rt WHERE rt.scope = e.scope AND rt.event_id = e.reply_to_id)
                    ) THEN 1 ELSE 0 END,
                    e.ts,
                    CASE WHEN e.reply_to_id IS NOT NULL THEN
                        (SELECT r.seq FROM events r WHERE r.scope = e.scope AND r.event_id = e.reply_to_id ORDER BY r.seq DESC LIMIT 1)
                    ELSE NULL END
             FROM events e
             WHERE e.scope = ?1 AND e.seq >= ?2 AND e.seq <= ?3 AND e.recalled_at IS NULL
               AND e.event_type IN ('message', 'poke', 'member_join', 'bot_reply', 'bot_followup', 'external_self_msg', 'compaction', 'worker_fold')
               AND (e.text_content IS NOT NULL OR (e.event_type = 'message' AND e.payload_json != '{}' AND e.payload_json != ''))
             ORDER BY e.seq ASC LIMIT ?4",
        )?;

        enum Zone3Piece {
            Assistant(String),
            SystemNote(String),
            Untrusted(String),
        }

        let mut prev_ts: Option<i64> = None;
        let mut prev_day: Option<String> = None;
        let mut pieces: Vec<Zone3Piece> = Vec::new();
        let mut checked_anchor_placeholder = false;
        let rows = stmt.query_map(
            params![active_scope.to_key(), window_start_seq, max_seq, cap as i64],
            |r| {
                let seq: i64 = r.get(0)?;
                let ev_type: String = r.get(1)?;
                let actor_name: String = r.get(2)?;
                let actor_id: String = r.get(3)?;
                let tier: String = r.get(4)?;
                let event_id: String = r.get(5)?;
                let platform: String = r.get(6)?;
                let reply_to_id: Option<String> = r.get(7)?;
                let text: Option<String> = r.get(8)?;
                let payload_json: String = r.get(9)?;
                let reply_recalled: i64 = r.get(10)?;
                let ev_ts: i64 = r.get(11)?;
                let reply_seq: Option<i64> = r.get(12)?;
                Ok((
                    seq,
                    ev_type,
                    actor_name,
                    actor_id,
                    tier,
                    event_id,
                    platform,
                    reply_to_id,
                    text,
                    payload_json,
                    reply_recalled,
                    ev_ts,
                    reply_seq,
                ))
            },
        )?;
        for row in rows {
            let (
                seq,
                ev_type,
                actor_name,
                actor_id,
                tier,
                event_id,
                platform,
                reply_to_id,
                text,
                payload_json,
                reply_recalled,
                ev_ts,
                reply_seq,
            ) = row?;
            if !checked_anchor_placeholder {
                checked_anchor_placeholder = true;
                if format == Zone3Format::Compact
                    && let Some(day) = frozen_anchor_day
                    && window_start_seq > 0
                    && seq > window_start_seq
                {
                    // Anchor row was recalled mid-burst: emit the immutable initial `<day>` marker
                    // so subsequent rows retain byte-identical prefixes in the warm KV-Cache.
                    pieces.push(Zone3Piece::Untrusted(format!("<day>{day}</day>")));
                    prev_day = Some(day.to_string());
                }
            }
            if ev_type == "bot_reply" || ev_type == "bot_followup" || ev_type == "external_self_msg"
            {
                if let Some(t) = text {
                    pieces.push(Zone3Piece::Assistant(t));
                    if ev_ts > 0 {
                        prev_ts = Some(ev_ts);
                    }
                }
            } else if ev_type == "compaction" || ev_type == "worker_fold" {
                if let Some(t) = text {
                    pieces.push(Zone3Piece::SystemNote(format!(
                        "<{ev_type}>{}</{ev_type}>",
                        escape_xml_text(&t)
                    )));
                    if ev_type == "compaction" {
                        prev_ts = None;
                        prev_day = None;
                    } else if ev_ts > 0 {
                        prev_ts = Some(ev_ts);
                    }
                }
            } else {
                let (attachments, mut reply_context, forward_context, _) =
                    parse_rich_payload(&payload_json);
                if reply_recalled != 0
                    && let Some(rid) = reply_to_id.as_deref()
                {
                    reply_context = Some(ReplyContext {
                        target_event_id: rid.to_string(),
                        unavailable_or_recalled: true,
                        ..Default::default()
                    });
                }
                if text.is_none()
                    && attachments.is_empty()
                    && reply_context.is_none()
                    && forward_context.is_none()
                {
                    continue;
                }
                let gap = prev_ts
                    .and_then(|pts| format_time_gap_divider(pts, ev_ts, time_gap_divider_secs));
                let rendered = match format {
                    Zone3Format::Xml => {
                        let ts_label = format_compact_msg_ts(ev_ts, tz_offset_hours);
                        let msg_xml = render_rich_msg_xml_with_ts(
                            &event_id,
                            ts_label.as_deref(),
                            &platform,
                            &actor_id,
                            &tier,
                            &actor_name,
                            reply_to_id.as_deref(),
                            text.as_deref(),
                            &attachments,
                            reply_context.as_ref(),
                            forward_context.as_ref(),
                        );
                        match gap {
                            Some(g) => format!("{g}\n{msg_xml}"),
                            None => msg_xml,
                        }
                    }
                    Zone3Format::Compact => {
                        let mut lines: Vec<String> = Vec::with_capacity(3);
                        if let Some(g) = gap {
                            lines.push(g);
                        }
                        if let Some(day_md) = format_compact_date_md(ev_ts, tz_offset_hours)
                            && prev_day.as_deref() != Some(day_md.as_str())
                        {
                            lines.push(format!("<day>{day_md}</day>"));
                            prev_day = Some(day_md);
                        }
                        let time_hm = format_compact_time_hm(ev_ts, tz_offset_hours);
                        let msg_id_label = format!("#{seq}");
                        let reply_label = reply_seq
                            .map(|s| format!("#{s}"))
                            .or_else(|| reply_to_id.clone());
                        lines.push(render_rich_msg_compact_with_ts(
                            &msg_id_label,
                            time_hm.as_deref(),
                            &actor_id,
                            &tier,
                            &actor_name,
                            reply_label.as_deref(),
                            text.as_deref(),
                            &attachments,
                            reply_context.as_ref(),
                            forward_context.as_ref(),
                        ));
                        lines.join("\n")
                    }
                };
                pieces.push(Zone3Piece::Untrusted(rendered));
                if ev_ts > 0 {
                    prev_ts = Some(ev_ts);
                }
            }
        }

        // Group contiguous pieces into strictly alternating `user` / `assistant` turns (required by
        // Anthropic Messages API). In `Compact` mode, wrap ONLY contiguous `Untrusted` message runs
        // inside `<messages>...</messages>` so trusted `<compaction>` / `<worker_fold>` system notes
        // remain strictly OUTSIDE the untrusted chat fence!
        let mut merged: Vec<ChatTurn> = Vec::new();
        let mut idx = 0;
        while idx < pieces.len() {
            match &pieces[idx] {
                Zone3Piece::Assistant(_) => {
                    let mut buf = String::new();
                    while idx < pieces.len() {
                        if let Zone3Piece::Assistant(s) = &pieces[idx] {
                            if !buf.is_empty() {
                                buf.push('\n');
                            }
                            buf.push_str(s);
                            idx += 1;
                        } else {
                            break;
                        }
                    }
                    merged.push(ChatTurn {
                        role: "assistant".to_string(),
                        content: buf,
                    });
                }
                Zone3Piece::SystemNote(_) | Zone3Piece::Untrusted(_) => {
                    let mut sub_blocks: Vec<String> = Vec::new();
                    while idx < pieces.len() {
                        match &pieces[idx] {
                            Zone3Piece::Assistant(_) => break,
                            Zone3Piece::SystemNote(s) => {
                                sub_blocks.push(s.clone());
                                idx += 1;
                            }
                            Zone3Piece::Untrusted(_) => {
                                let mut run: Vec<&str> = Vec::new();
                                while idx < pieces.len() {
                                    if let Zone3Piece::Untrusted(s) = &pieces[idx] {
                                        run.push(s.as_str());
                                        idx += 1;
                                    } else {
                                        break;
                                    }
                                }
                                let joined = run.join("\n");
                                match format {
                                    Zone3Format::Xml => sub_blocks.push(joined),
                                    Zone3Format::Compact => {
                                        sub_blocks
                                            .push(format!("<messages>\n{joined}\n</messages>"));
                                    }
                                }
                            }
                        }
                    }
                    merged.push(ChatTurn {
                        role: "user".to_string(),
                        content: sub_blocks.join("\n"),
                    });
                }
            }
        }
        Ok(merged)
        })
    }

    /// Loads a bounded, recall-safe recent dialogue tail (up to `max_messages`, `<= max_chars`)
    /// over the WAL read pool for `SlowWorker` anaphora resolution (`<recent_dialogue>`).
    pub fn load_recent_dialogue_tail(
        &self,
        active_scope: &ActiveScope,
        exclude_event_ids: &[String],
        as_of_seq: Option<i64>,
        max_messages: usize,
        max_chars: usize,
    ) -> Result<Option<String>, MemoryError> {
        if max_messages == 0 || max_chars == 0 {
            return Ok(None);
        }
        self.with_read_conn(|conn| {
            let max_seq = as_of_seq.unwrap_or(i64::MAX);
            let fetch_limit = (max_messages + exclude_event_ids.len() + 4) as i64;
            let mut stmt = conn.prepare(
                "SELECT event_id, event_type, COALESCE(actor_name, actor_id), actor_id, text_content, payload_json, trust_tier
                 FROM events
                 WHERE scope = ?1 AND seq <= ?2 AND recalled_at IS NULL
                   AND event_type IN ('message', 'bot_reply', 'bot_followup', 'external_self_msg')
                   AND (text_content IS NOT NULL OR (event_type = 'message' AND payload_json != '{}' AND payload_json != ''))
                 ORDER BY seq DESC
                 LIMIT ?3",
            )?;
            let mut lines: Vec<String> = Vec::new();
            let rows = stmt.query_map(params![active_scope.to_key(), max_seq, fetch_limit], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, Option<String>>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?,
                ))
            })?;
            for row in rows {
                if lines.len() >= max_messages {
                    break;
                }
                let (eid, ev_type, actor_name, actor_id, text_opt, payload_json, trust_tier) =
                    row?;
                if exclude_event_ids.iter().any(|x| x == &eid) {
                    continue;
                }
                let (atts, rc, fc, _) = parse_rich_payload(&payload_json);
                let body = if atts.is_empty() && rc.is_none() && fc.is_none() {
                    text_opt.unwrap_or_default()
                } else {
                    render_event_plain_summary(text_opt.as_deref(), &atts, rc.as_ref(), fc.as_ref())
                        .unwrap_or_default()
                };
                let compact: String = body.split_whitespace().collect::<Vec<_>>().join(" ");
                if compact.is_empty() {
                    continue;
                }
                let clipped: String = compact.chars().take(180).collect();
                let speaker = if ev_type == "external_self_msg" {
                    "assistant[untrusted]".to_string()
                } else if ev_type == "bot_reply" || ev_type == "bot_followup" {
                    if trust_tier == "OWNER" {
                        "assistant".to_string()
                    } else {
                        // Autonomous wakeup/webhook/reminder replies are persisted at <= TRUSTED
                        // and must stay distinguishable from clean direct Owner-DM turns!
                        "assistant[untrusted]".to_string()
                    }
                } else if actor_id.is_empty() || actor_name == actor_id {
                    actor_name
                } else {
                    format!("{actor_name}(@{actor_id})")
                };
                lines.push(format!("{speaker}: {clipped}"));
            }
            if lines.is_empty() {
                return Ok(None);
            }
            lines.reverse();
            let mut total = 0usize;
            let mut bounded = Vec::with_capacity(lines.len());
            for line in lines.into_iter().rev() {
                let len = line.chars().count() + 1;
                if total + len > max_chars && !bounded.is_empty() {
                    break;
                }
                total += len;
                bounded.push(line);
            }
            bounded.reverse();
            let mut out = bounded.join("\n");
            if out.chars().count() > max_chars {
                out = out.chars().take(max_chars).collect();
            }
            Ok(Some(out))
        })
    }

    /// Checks whether any non-recalled visible chat event in `scope` was persisted AFTER
    /// `target_event_id` (used for send-time Dynamic Quoting so quiet linear replies drop
    /// redundant quote boxes while interrupted or burst-back-referenced replies keep quoting).
    /// Returns `Ok(true)` fail-safe when `target_event_id` is not found in SQLite.
    pub fn has_newer_visible_event_after(
        &self,
        scope: &ActiveScope,
        target_event_id: &str,
    ) -> Result<bool, MemoryError> {
        self.with_read_conn(|conn| {
            let scope_key = scope.to_key();
            let target_seq: Option<i64> = conn
                .query_row(
                    "SELECT seq FROM events
                     WHERE scope = ?1 AND event_id = ?2
                     ORDER BY seq DESC LIMIT 1",
                    params![scope_key, target_event_id],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(t_seq) = target_seq else {
                return Ok(true);
            };
            let has_newer: bool = conn.query_row(
                "SELECT EXISTS(
                   SELECT 1 FROM events
                   WHERE scope = ?1 AND seq > ?2 AND recalled_at IS NULL
                     AND event_type IN ('message', 'poke', 'member_join', 'bot_reply', 'bot_followup', 'external_self_msg')
                 )",
                params![scope_key, t_seq],
                |r| r.get(0),
            )?;
            Ok(has_newer)
        })
    }

    /// Counts non-recalled visible human group messages persisted AFTER `primary_event_id` and
    /// returns up to 4 compact snippets for the RFC-0005 §6.2 Replannable Slow-Task Delivery Gate.
    /// Counts visible human group messages arriving AFTER `primary_event_id` (RFC-0005 §6.2).
    pub fn count_newer_visible_group_messages_after(
        &self,
        scope: &ActiveScope,
        primary_event_id: &str,
    ) -> Result<(usize, Vec<String>), MemoryError> {
        self.count_newer_visible_group_messages_excluding(scope, primary_event_id, &[])
    }

    /// Counts visible human group messages arriving AFTER the entire triggering burst + mid-flight
    /// `steer()` events (`primary_event_id` union `source_event_ids`), excluding those events so
    /// same-burst coalesced messages and requester steers are never miscounted as newer chatter.
    pub fn count_newer_visible_group_messages_excluding(
        &self,
        scope: &ActiveScope,
        primary_event_id: &str,
        source_event_ids: &[String],
    ) -> Result<(usize, Vec<String>), MemoryError> {
        self.with_read_conn(|conn| {
            let scope_key = scope.to_key();
            let mut excluded: std::collections::HashSet<&str> = std::collections::HashSet::new();
            if !primary_event_id.trim().is_empty() {
                excluded.insert(primary_event_id);
            }
            for eid in source_event_ids {
                if !eid.trim().is_empty() {
                    excluded.insert(eid.as_str());
                }
            }
            let mut max_anchor_seq: Option<i64> = None;
            for eid in &excluded {
                if let Some(s) = conn
                    .query_row(
                        "SELECT seq FROM events
                         WHERE scope = ?1 AND event_id = ?2
                         ORDER BY seq DESC LIMIT 1",
                        params![scope_key, eid],
                        |r| r.get::<_, i64>(0),
                    )
                    .optional()?
                {
                    max_anchor_seq = Some(max_anchor_seq.map_or(s, |prev| prev.max(s)));
                }
            }
            let Some(t_seq) = max_anchor_seq else {
                return Ok((0, Vec::new()));
            };
            let mut stmt = conn.prepare(
                "SELECT event_id, COALESCE(actor_name, actor_id), COALESCE(text_content, '')
                 FROM events
                 WHERE scope = ?1 AND seq > ?2 AND recalled_at IS NULL
                   AND event_type = 'message'
                   AND trust_tier != 'BOT'
                 ORDER BY seq ASC",
            )?;
            let mut total = 0usize;
            let mut recent: Vec<String> = Vec::new();
            for row in stmt.query_map(params![scope_key, t_seq], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })? {
                let (eid, who, txt) = row?;
                if excluded.contains(eid.as_str()) {
                    continue;
                }
                total += 1;
                let compact: String = txt.split_whitespace().collect::<Vec<_>>().join(" ");
                let clipped: String = compact.chars().take(120).collect();
                recent.push(format!("{who}: {clipped}"));
            }
            if recent.len() > 4 {
                recent = recent.split_off(recent.len() - 4);
            }
            Ok((total, recent))
        })
    }

    /// Queries persisted high-salience (`>= min_salience`) non-recalled, non-forwarded human
    /// messages since `since_ts` for RFC-0005 §6.2 Zero-Cost Proactive Grounding (`$0` LLM cost on `Ignore`).
    pub fn load_high_salience_recent_events(
        &self,
        scope: &ActiveScope,
        min_salience: f64,
        since_ts: i64,
        limit: usize,
    ) -> Result<Vec<(i64, String, String, f64)>, MemoryError> {
        let lim = limit.clamp(1, 12) as i64;
        self.with_read_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT seq, COALESCE(actor_name, actor_id), COALESCE(text_content, ''), salience, payload_json
                 FROM events
                 WHERE scope = ?1
                   AND event_type = 'message'
                   AND recalled_at IS NULL
                   AND trust_tier IN ('OWNER', 'TRUSTED', 'MEMBER')
                   AND salience >= ?2
                   AND ts >= ?3
                 ORDER BY salience DESC, seq DESC
                 LIMIT ?4",
            )?;
            let mut out = Vec::new();
            let rows = stmt.query_map(params![scope.to_key(), min_salience, since_ts, lim * 2], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, f64>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })?;
            for row in rows {
                let (seq, actor, text, sal, payload_json) = row?;
                if is_forwarded_payload(&payload_json) {
                    continue;
                }
                let compact: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
                if compact.is_empty() {
                    continue;
                }
                let clipped: String = compact.chars().take(140).collect();
                out.push((seq, actor, clipped, sal));
                if out.len() >= lim as usize {
                    break;
                }
            }
            Ok(out)
        })
    }
}
