use super::*;

impl ScopedMemoryStore {
    /// Lightweight `mtime`-cached sync detecting manual disk edits and rebuilding derived `wiki_chunks_fts`.
    pub fn sync_disk_wiki(&self, scope: &MemoryScope) -> Result<Vec<String>, MemoryError> {
        let _io_guard = self.disk_io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let dir = self.scope_dir(scope);
        if !dir.exists() {
            return Ok(Vec::new());
        }
        let now_ts = now_epoch_ms();
        let mut changed = Vec::new();

        for fname in [
            WikiFilename::Index,
            WikiFilename::Lore,
            WikiFilename::Timeline,
            WikiFilename::People,
        ] {
            let path = dir.join(fname.as_str());
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
            {
                let cache = self.mtime_cache.lock().unwrap_or_else(|e| e.into_inner());
                if cache.get(&path) == Some(&mtime) {
                    continue; // Fast-path skip without disk read or SHA256!
                }
            }

            let content = fs::read_to_string(&path)?;
            let sha = sha256_hex(&content);
            {
                let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
                let existing_sha: Option<String> = conn
                    .query_row(
                        "SELECT sha256 FROM wiki_snapshots WHERE scope = ?1 AND filename = ?2 ORDER BY at_seq DESC LIMIT 1",
                        params![scope.to_key(), fname.as_str()],
                        |r| r.get(0),
                    )
                    .optional()?;

                if existing_sha.as_deref() != Some(sha.as_str()) {
                    let author = if existing_sha.is_none() {
                        "init"
                    } else {
                        "human"
                    };
                    let tx = conn.transaction()?;
                    let snap_seq = latest_scope_seq(&tx, scope)?;
                    self.record_snapshot_and_chunks_in_tx(
                        &tx, scope, fname, snap_seq, &sha, &content, author, now_ts,
                    )?;
                    tx.commit()?;
                    self.wiki_dirty_notify.notify_one();
                    changed.push(fname.as_str().to_string());
                }
            }
            self.mtime_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(path, mtime);
        }
        Ok(changed)
    }

    /// Pre-checks a batch of `(WikiFilename, CasExpectation)` against current disk contents
    /// before Dreaming commits any partial writes, catching BOTH modified files (`ExpectSha`)
    /// AND concurrently created brand-new files (`ExpectAbsent`).
    pub fn preflight_check_wiki_shas(
        &self,
        target_scope: &MemoryScope,
        checks: &[(WikiFilename, CasExpectation<'_>)],
    ) -> Result<Vec<String>, MemoryError> {
        let _io_guard = self.disk_io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let dir = self.scope_dir(target_scope);
        let mut conflicts = Vec::new();
        for (fname, expected) in checks {
            let path = dir.join(fname.as_str());
            match expected {
                CasExpectation::Unchecked => {}
                CasExpectation::ExpectAbsent => {
                    if path.exists() {
                        conflicts.push(path.display().to_string());
                    }
                }
                CasExpectation::ExpectSha(exp) => {
                    let actual = if path.exists() {
                        sha256_hex(&fs::read_to_string(&path)?)
                    } else {
                        String::new()
                    };
                    if actual != *exp {
                        conflicts.push(path.display().to_string());
                    }
                }
            }
        }
        Ok(conflicts)
    }

    /// Multi-file atomic Dreaming commit under a single `disk_io_lock`:
    /// Preflight-validates ALL candidate files (IFC, CAS, pin reassembly, INDEX length, `[fact]`/`ev:<seq>` provenance,
    /// persona-override quarantine) BEFORE touching any file on disk so a failure in `lore.md` or `people.md`
    /// NEVER leaves `INDEX.md` partially mutated!
    pub fn atomic_write_wiki_batch_with_cas(
        &self,
        source_scope: &MemoryScope,
        actor_tier: crate::core::types::TrustTier,
        target_scope: &MemoryScope,
        writes: &[(WikiFilename, CasExpectation<'_>, &str)],
        explicit_owner_public_update: bool,
    ) -> Result<Vec<(WikiFilename, String)>, MemoryError> {
        self.firewall.assert_write_allowed(
            source_scope,
            actor_tier,
            target_scope,
            explicit_owner_public_update,
        )?;
        if writes.is_empty() {
            return Ok(Vec::new());
        }

        let _io_guard = self.disk_io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let dir = self.scope_dir(target_scope);
        let mut prepared: Vec<(WikiFilename, PathBuf, String)> = Vec::with_capacity(writes.len());

        // Phase 1: Validate EVERY file completely before any disk write!
        for &(filename, expected_base, new_body) in writes {
            let path = dir.join(filename.as_str());
            let existing = if path.exists() {
                Some(fs::read_to_string(&path)?)
            } else {
                None
            };
            let final_content = self.validate_prepared_wiki_content(
                target_scope,
                filename,
                &path,
                existing.as_deref(),
                expected_base,
                new_body,
                explicit_owner_public_update,
            )?;
            prepared.push((filename, path, final_content));
        }

        // Phase 2: All guardrails passed -> atomically write disk files and commit snapshots/chunks in ONE transaction
        fs::create_dir_all(&dir)?;
        let mut written_shas = Vec::with_capacity(prepared.len());
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let snap_seq = latest_scope_seq(&tx, target_scope)?;
        let now_ts = now_epoch_ms();
        for (filename, path, final_content) in prepared {
            atomic_write_windows_safe(&path, &final_content)?;
            self.invalidate_mtime_cache(&path);
            let new_sha = sha256_hex(&final_content);
            self.record_snapshot_and_chunks_in_tx(
                &tx,
                target_scope,
                filename,
                snap_seq,
                &new_sha,
                &final_content,
                "dreaming",
                now_ts,
            )?;
            written_shas.push((filename, new_sha));
        }
        tx.commit()?;
        self.wiki_dirty_notify.notify_one();
        Ok(written_shas)
    }

    /// Atomic single-file CAS write for Dreaming (delegates to `atomic_write_wiki_batch_with_cas`).
    #[allow(clippy::too_many_arguments)]
    pub fn atomic_write_wiki_with_cas(
        &self,
        source_scope: &MemoryScope,
        actor_tier: crate::core::types::TrustTier,
        target_scope: &MemoryScope,
        filename: WikiFilename,
        expected_base: CasExpectation<'_>,
        new_body: &str,
        explicit_owner_public_update: bool,
    ) -> Result<String, MemoryError> {
        let mut res = self.atomic_write_wiki_batch_with_cas(
            source_scope,
            actor_tier,
            target_scope,
            &[(filename, expected_base, new_body)],
            explicit_owner_public_update,
        )?;
        Ok(res.pop().map(|(_, sha)| sha).unwrap_or_default())
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_prepared_wiki_content(
        &self,
        target_scope: &MemoryScope,
        filename: WikiFilename,
        path: &Path,
        existing: Option<&str>,
        expected_base: CasExpectation<'_>,
        new_body: &str,
        explicit_owner_public_update: bool,
    ) -> Result<String, MemoryError> {
        match expected_base {
            CasExpectation::Unchecked => {}
            CasExpectation::ExpectAbsent => {
                if let Some(cur) = existing {
                    return Err(MemoryError::CasConflict {
                        path: path.display().to_string(),
                        expected: "<absent>".to_string(),
                        actual: sha256_hex(cur),
                    });
                }
            }
            CasExpectation::ExpectSha(expected) => {
                let actual = existing.map(sha256_hex).unwrap_or_default();
                if actual != expected {
                    return Err(MemoryError::CasConflict {
                        path: path.display().to_string(),
                        expected: expected.to_string(),
                        actual,
                    });
                }
            }
        }

        // Preserve existing human pins byte-for-byte AND strip any newly forged `<!-- pin -->` blocks!
        let final_content = match existing {
            Some(old) => preserve_pin_blocks(old, new_body),
            None => preserve_pin_blocks("", new_body),
        };

        // Check INDEX.md length guardrail AFTER pin reassembly so on-disk file strictly obeys the cap
        if filename == WikiFilename::Index
            && !explicit_owner_public_update
            && final_content.chars().count() > 2_400
        {
            return Err(MemoryError::PolicyViolation(format!(
                "INDEX.md exceeds 2400-char guardrail after pin reassembly (got {} chars)",
                final_content.chars().count()
            )));
        }

        let existing_lines: std::collections::HashSet<&str> = existing
            .map(|old| old.lines().map(str::trim).collect())
            .unwrap_or_default();

        if matches!(target_scope, MemoryScope::OwnerCanonical) {
            let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            for line in final_content.lines() {
                if existing_lines.contains(line.trim()) {
                    continue;
                }
                if crate::persona::is_persona_override_directive(line) {
                    return Err(MemoryError::PolicyViolation(
                        "blocked persona-override directive from entering owner/canonical memory"
                            .to_string(),
                    ));
                }
                // Verify EVERY `ev:<seq>` cited in newly added OwnerCanonical lines exists as a
                // non-recalled `'message'` event belonging to a verified Owner `private/*` scope
                // (blocks in-flight recall resurrection and non-Owner scope smuggling).
                for seq in extract_ev_refs(line) {
                    let ev_scope_str: Option<String> = conn
                        .query_row(
                            "SELECT scope FROM events
                             WHERE seq = ?1 AND event_type = 'message' AND recalled_at IS NULL",
                            params![seq],
                            |r| r.get(0),
                        )
                        .optional()?;
                    let valid = ev_scope_str
                        .as_deref()
                        .and_then(|s| ActiveScope::try_from(s.to_string()).ok())
                        .is_some_and(|sc| self.firewall.is_verified_owner_private_scope(&sc));
                    if !valid {
                        return Err(MemoryError::InvalidEvidenceRef(
                            seq,
                            target_scope.to_key(),
                        ));
                    }
                }
            }
        }
        if let MemoryScope::Active(active) = target_scope {
            let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            // 1. Verify EVERY cited ev:<seq> exists in this scope as a non-recalled `'message'`
            for seq in extract_ev_refs(&final_content) {
                let exists: Option<i64> = conn
                    .query_row(
                        "SELECT seq FROM events WHERE seq = ?1 AND scope = ?2 AND event_type = 'message' AND recalled_at IS NULL",
                        params![seq, active.to_key()],
                        |r| r.get(0),
                    )
                    .optional()?;
                if exists.is_none() {
                    return Err(MemoryError::InvalidEvidenceRef(seq, active.to_key()));
                }
            }
            // 2. Enforce persona-override quarantine and `[fact]` provenance on every new/modified line
            let mut card_owner: Option<&str> = None;
            for line in final_content.lines() {
                if filename == WikiFilename::People
                    && let Some(rest) = line.trim().strip_prefix("## @")
                {
                    card_owner = rest.split_whitespace().next();
                }
                if existing_lines.contains(line.trim()) {
                    continue;
                }
                if crate::persona::is_persona_override_directive(line) {
                    return Err(MemoryError::PolicyViolation(
                        "blocked persona-override directive from entering long-term memory"
                            .to_string(),
                    ));
                }
                if line.to_ascii_lowercase().contains("[fact") {
                    let refs = extract_ev_refs(line);
                    if refs.is_empty() {
                        return Err(MemoryError::PolicyViolation(
                            "[fact] line missing required ev:<seq> citation".to_string(),
                        ));
                    }
                    for seq in refs {
                        let cited: Option<(String, String, String)> = conn
                            .query_row(
                                "SELECT trust_tier, actor_id, payload_json FROM events WHERE seq = ?1 AND scope = ?2 AND event_type = 'message' AND recalled_at IS NULL",
                                params![seq, active.to_key()],
                                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                            )
                            .optional()?;
                        // Forwarded third-party content is ALWAYS untrusted external text and can NEVER
                        // back a `[fact]` in ANY memory file (`INDEX.md`, `lore.md`, `timeline.md`, `people.md`).
                        if let Some((_, author, payload_json)) = cited.as_ref() {
                            if is_forwarded_payload(payload_json) {
                                return Err(MemoryError::PolicyViolation(format!(
                                    "ev:{seq} is a forwarded message; forwarded third-party content cannot back a [fact]"
                                )));
                            }
                            // Subject-bound facts: on a people card only the person's OWN direct message
                            // can establish a `[fact]`. Gossip or teasing is at most a `claim`.
                            if filename == WikiFilename::People
                                && card_owner != Some(author.as_str())
                            {
                                return Err(MemoryError::PolicyViolation(format!(
                                    "ev:{seq} was written by `{author}`, not by the card's subject `{}`; a people-card [fact] must cite its subject's own message",
                                    card_owner.unwrap_or("<no card>")
                                )));
                            }
                        }
                        match cited.as_ref().map(|(tier, _, _)| tier.as_str()) {
                            Some("OWNER" | "TRUSTED" | "MEMBER") => {}
                            Some(other) => {
                                return Err(MemoryError::PolicyViolation(format!(
                                    "ev:{seq} has trust_tier `{other}` and cannot back a [fact]"
                                )));
                            }
                            None => {
                                return Err(MemoryError::InvalidEvidenceRef(seq, active.to_key()));
                            }
                        }
                    }
                }
            }
        }
        Ok(final_content)
    }

    pub fn get_injected_context(
        &self,
        active_scope: &ActiveScope,
        as_of_seq: Option<i64>,
        active_actor_ids: &[String],
    ) -> Result<InjectedMemoryContext, MemoryError> {
        self.get_injected_context_with_options(active_scope, as_of_seq, active_actor_ids, &[], &[])
    }

    pub fn get_injected_context_with_options(
        &self,
        active_scope: &ActiveScope,
        as_of_seq: Option<i64>,
        active_actor_ids: &[String],
        extra_mentioned_actor_ids: &[String],
        mounted_knowledge_packs: &[String],
    ) -> Result<InjectedMemoryContext, MemoryError> {
        let is_owner_dm = self.firewall.is_verified_owner_private_scope(active_scope);
        let mut custom_knowledge_always = String::new();
        if as_of_seq.is_none() {
            let _ = self.sync_disk_wiki(&MemoryScope::SelfPublic);
            let _ = self.sync_disk_wiki(&active_scope.as_memory_scope());
            if is_owner_dm {
                let _ = self.sync_disk_wiki(&MemoryScope::OwnerCanonical);
            }
            if let Ok(always) = self.sync_knowledge_for_scope(active_scope, mounted_knowledge_packs)
            {
                custom_knowledge_always = always;
            }
        }

        let self_index =
            self.read_wiki_text(&MemoryScope::SelfPublic, WikiFilename::Index, as_of_seq)?;
        let scope_index = self.read_wiki_text(
            &active_scope.as_memory_scope(),
            WikiFilename::Index,
            as_of_seq,
        )?;
        let owner_canonical_summary = if is_owner_dm {
            let mut parts = Vec::new();
            let canon_idx = self.read_wiki_text(
                &MemoryScope::OwnerCanonical,
                WikiFilename::Index,
                as_of_seq,
            )?;
            if !canon_idx.trim().is_empty() {
                parts.push(canon_idx.trim().to_string());
            }
            let canon_tl = self.read_wiki_text(
                &MemoryScope::OwnerCanonical,
                WikiFilename::Timeline,
                as_of_seq,
            )?;
            if !canon_tl.trim().is_empty() {
                let clipped: String = canon_tl.trim().chars().take(1_200).collect();
                parts.push(clipped);
            }
            parts.join("\n\n")
        } else {
            String::new()
        };

        let mut ordered_actor_ids: Vec<String> = Vec::new();
        let mut mentioned_set: HashSet<String> = HashSet::new();
        if active_scope.is_group() {
            for aid in active_actor_ids.iter().take(4) {
                if !ordered_actor_ids.contains(aid) {
                    ordered_actor_ids.push(aid.clone());
                }
            }
            for aid in extra_mentioned_actor_ids.iter().take(3) {
                mentioned_set.insert(aid.clone());
                if !ordered_actor_ids.contains(aid) && ordered_actor_ids.len() < 6 {
                    ordered_actor_ids.push(aid.clone());
                }
            }
        }

        let people_sections = if active_scope.is_group() && !ordered_actor_ids.is_empty() {
            let people_md = self.read_wiki_text(
                &active_scope.as_memory_scope(),
                WikiFilename::People,
                as_of_seq,
            )?;
            parse_people_sections(&people_md)
        } else {
            HashMap::new()
        };

        let (active_speaker_cards, intraday_highlights, group_expression_cues) = self.with_read_conn(|conn| {
        let mut active_speaker_cards = Vec::new();
        if active_scope.is_group() && !ordered_actor_ids.is_empty() {
            let alias_map = if as_of_seq.is_none() {
                crate::memory::v2_store::load_actor_aliases_in_conn(
                    conn,
                    &active_scope.to_key(),
                    &ordered_actor_ids,
                )?
            } else {
                HashMap::new()
            };
            for actor_id in &ordered_actor_ids {
                let aliases = alias_map.get(actor_id).cloned().unwrap_or_default();
                if let Some(card) = people_sections.get(actor_id) {
                    let missing_aliases: Vec<&str> = aliases
                        .iter()
                        .map(String::as_str)
                        .filter(|a| !card.contains(*a))
                        .collect();
                    if missing_aliases.is_empty() {
                        active_speaker_cards.push(card.clone());
                    } else {
                        active_speaker_cards.push(format!(
                            "{}\n- Aliases: {}",
                            card.trim_end(),
                            aliases.join(" / ")
                        ));
                    }
                } else if as_of_seq.is_none()
                    && (aliases.len() >= 2
                        || (mentioned_set.contains(actor_id) && !aliases.is_empty()))
                {
                    active_speaker_cards.push(format!(
                        "## @{actor_id}\n- Aliases: {}",
                        aliases.join(" / ")
                    ));
                }
            }
        }
        // For historical `as_of_seq` replays, compute historical dreaming watermark instead of future live cursor!
        let last_dreamed_seq: i64 = if let Some(seq_cap) = as_of_seq {
            conn.query_row(
                "SELECT COALESCE(MAX(at_seq), 0) FROM wiki_snapshots
                 WHERE scope = ?1 AND author = 'dreaming' AND at_seq <= ?2",
                params![active_scope.to_key(), seq_cap],
                |r| r.get(0),
            )
            .unwrap_or(0)
        } else {
            conn.query_row(
                "SELECT last_dreamed_seq FROM dream_cursors WHERE scope = ?1",
                params![active_scope.to_key()],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0)
        };
        let max_seq = as_of_seq.unwrap_or(i64::MAX);
        let mut stmt = conn.prepare(
            "SELECT e.seq, e.ts, e.actor_id, COALESCE(e.actor_name, e.actor_id), e.text_content, e.payload_json, e.reply_to_id,
                    CASE WHEN e.reply_to_id IS NOT NULL AND (
                        EXISTS(SELECT 1 FROM events r WHERE r.scope = e.scope AND r.event_id = e.reply_to_id AND r.recalled_at IS NOT NULL)
                        OR EXISTS(SELECT 1 FROM recall_tombstones rt WHERE rt.scope = e.scope AND rt.event_id = e.reply_to_id)
                    ) THEN 1 ELSE 0 END
             FROM events e
             WHERE e.scope = ?1 AND e.seq > ?2 AND e.seq <= ?3
               AND e.salience >= 1.0 AND e.recalled_at IS NULL
               AND (e.text_content IS NOT NULL OR (e.payload_json != '{}' AND e.payload_json != ''))
               AND e.event_type = 'message'
               AND e.trust_tier IN ('OWNER', 'TRUSTED', 'MEMBER')
             ORDER BY e.seq DESC LIMIT 8",
        )?;
        let intraday_highlights = stmt
            .query_map(
                params![active_scope.to_key(), last_dreamed_seq, max_seq],
                |r| {
                    let seq: i64 = r.get(0)?;
                    let ts: i64 = r.get(1)?;
                    let actor_id: String = r.get(2)?;
                    let actor_name: String = r.get(3)?;
                    let text_opt: Option<String> = r.get(4)?;
                    let payload_json: String = r.get(5)?;
                    let reply_to_id: Option<String> = r.get(6)?;
                    let reply_recalled: i64 = r.get(7)?;
                    let (atts, mut rc, fc, _) = parse_rich_payload(&payload_json);
                    if reply_recalled != 0
                        && let Some(rid) = reply_to_id.as_deref()
                    {
                        rc = Some(ReplyContext {
                            target_event_id: rid.to_string(),
                            unavailable_or_recalled: true,
                            ..Default::default()
                        });
                    }
                    let rendered = if atts.is_empty() && rc.is_none() && fc.is_none() {
                        text_opt
                    } else {
                        render_event_plain_summary(
                            text_opt.as_deref(),
                            &atts,
                            rc.as_ref(),
                            fc.as_ref(),
                        )
                    };
                    Ok(rendered.map(|text| IntradayHighlight {
                        seq,
                        ts,
                        actor_id,
                        actor_name,
                        text,
                    }))
                },
            )?
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .collect();

        let group_expression_cues = if active_scope.is_group() && as_of_seq.is_none() {
            crate::memory::expressions::load_active_group_expressions_in_conn(
                conn,
                &active_scope.to_key(),
                crate::memory::expressions::EXPR_MAX_ZONE4_LINES,
            )?
            .into_iter()
            .map(|r| format!("{} -> {}", r.situation.trim(), r.style_cue.trim()))
            .collect()
        } else {
            Vec::new()
        };

        Ok((active_speaker_cards, intraday_highlights, group_expression_cues))
        })?;

        Ok(InjectedMemoryContext {
            self_index,
            scope_index,
            owner_canonical_summary,
            custom_knowledge_always,
            active_speaker_cards,
            intraday_highlights,
            group_expression_cues,
        })
    }


    /// Lists up to `limit` unembedded `wiki_chunks` for the given `model_fingerprint` under a short read lock.
    pub fn list_unembedded_wiki_chunks(
        &self,
        model_fingerprint: &str,
        limit: usize,
    ) -> Result<Vec<PendingWikiEmbed>, MemoryError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT wc.scope, wc.filename, wc.heading, wc.raw_excerpt, wc.chunk_hash
             FROM wiki_chunks wc
             WHERE wc.chunk_hash != ''
               AND NOT EXISTS (
                   SELECT 1 FROM memory_embeddings me
                   WHERE me.scope = wc.scope
                     AND me.source_kind = 'wiki'
                     AND me.source_key = wc.chunk_hash
                     AND me.model_fingerprint = ?1
               )
             GROUP BY wc.scope, wc.chunk_hash
             ORDER BY wc.chunk_id ASC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![model_fingerprint, limit as i64], |r| {
                let scope: String = r.get(0)?;
                let filename: String = r.get(1)?;
                let heading: String = r.get(2)?;
                let raw_excerpt: String = r.get(3)?;
                let chunk_hash: String = r.get(4)?;
                let embed_text = format_wiki_embed_text(&heading, &raw_excerpt);
                Ok(PendingWikiEmbed {
                    scope,
                    filename,
                    heading,
                    chunk_hash,
                    embed_text,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Commits quantized `i8` wiki vectors using a CAS existence guard (`WHERE EXISTS` in `wiki_chunks`)
    /// so an in-flight `Recall` / `Edit` / `Dreaming` deletion can NEVER be resurrected.
    pub fn upsert_wiki_embeddings_cas(
        &self,
        model_fingerprint: &str,
        items: &[(String, String, Vec<u8>)],
        now_ts: i64,
    ) -> Result<usize, MemoryError> {
        if items.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let mut inserted = 0usize;
        for (scope_key, chunk_hash, vec_i8) in items {
            let dims = vec_i8.len();
            if !(64..=1536).contains(&dims) {
                continue;
            }
            let changed = tx.execute(
                "INSERT OR REPLACE INTO memory_embeddings
                   (scope, source_kind, source_key, source_sha256, model_fingerprint, dims, vec_i8, updated_at)
                 SELECT ?1, 'wiki', ?2, ?2, ?3, ?4, ?5, ?6
                 WHERE EXISTS (
                   SELECT 1 FROM wiki_chunks wc WHERE wc.scope = ?1 AND wc.chunk_hash = ?2
                 )",
                params![scope_key, chunk_hash, model_fingerprint, dims as i64, vec_i8, now_ts],
            )?;
            inserted += changed;
        }
        tx.commit()?;
        Ok(inserted)
    }

    /// Removes derived vectors belonging to outdated embedding models or dimensions.
    pub fn prune_stale_model_embeddings(
        &self,
        current_fingerprint: &str,
    ) -> Result<usize, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let deleted = conn.execute(
            "DELETE FROM memory_embeddings WHERE model_fingerprint != ?1",
            params![current_fingerprint],
        )?;
        Ok(deleted)
    }

    /// Counts live wiki vector rows stored for `scope` and `model_fingerprint`.
    pub fn count_wiki_embeddings(
        &self,
        scope: &MemoryScope,
        model_fingerprint: &str,
    ) -> Result<usize, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memory_embeddings
             WHERE scope = ?1 AND source_kind = 'wiki' AND model_fingerprint = ?2",
            params![scope.to_key(), model_fingerprint],
            |r| r.get(0),
        )?;
        Ok(count.max(0) as usize)
    }


    pub(super) fn invalidate_mtime_cache(&self, path: &Path) {
        self.mtime_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(path);
    }

    pub(super) fn scope_dir(&self, scope: &MemoryScope) -> PathBuf {
        match scope {
            MemoryScope::SelfPublic => self.wiki_root.join("self"),
            MemoryScope::OwnerCanonical => self.wiki_root.join("owner").join("canonical"),
            MemoryScope::Active(ActiveScope::Group { platform, id }) => {
                self.wiki_root.join("groups").join(platform).join(id)
            }
            MemoryScope::Active(ActiveScope::Private { platform, id }) => {
                self.wiki_root.join("private").join(platform).join(id)
            }
        }
    }

    fn read_wiki_text(
        &self,
        scope: &MemoryScope,
        filename: WikiFilename,
        as_of_seq: Option<i64>,
    ) -> Result<String, MemoryError> {
        if let Some(seq) = as_of_seq {
            return self.with_read_conn(|conn| {
                let content: Option<String> = conn
                    .query_row(
                        "SELECT b.content
                         FROM wiki_snapshots s
                         JOIN wiki_blobs b ON b.sha256 = s.sha256
                         WHERE s.scope = ?1 AND s.filename = ?2 AND s.at_seq <= ?3 AND b.redacted_at IS NULL
                         ORDER BY s.at_seq DESC LIMIT 1",
                        params![scope.to_key(), filename.as_str(), seq],
                        |r| r.get(0),
                    )
                    .optional()?;
                Ok(content.unwrap_or_default())
            });
        }

        let path = self.scope_dir(scope).join(filename.as_str());
        if path.exists() {
            Ok(fs::read_to_string(path)?)
        } else {
            Ok(String::new())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_snapshot_and_chunks_in_tx(
        &self,
        tx: &rusqlite::Transaction<'_>,
        scope: &MemoryScope,
        filename: WikiFilename,
        at_seq: i64,
        sha: &str,
        content: &str,
        author: &str,
        now_ts: i64,
    ) -> Result<(), MemoryError> {
        tx.execute(
            "INSERT OR IGNORE INTO wiki_blobs (sha256, content) VALUES (?1, ?2)",
            params![sha, content],
        )?;
        tx.execute(
            "INSERT INTO wiki_snapshots (scope, filename, at_seq, sha256, author, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(scope, filename, at_seq) DO UPDATE SET sha256=excluded.sha256, author=excluded.author, created_at=excluded.created_at",
            params![scope.to_key(), filename.as_str(), at_seq, sha, author, now_ts],
        )?;

        tx.execute(
            "DELETE FROM wiki_chunks WHERE scope = ?1 AND filename = ?2",
            params![scope.to_key(), filename.as_str()],
        )?;
        for chunk in split_markdown_chunks_for_file(filename, content) {
            let seg = self.segment_text(&format!("{} {}", chunk.heading, chunk.raw_excerpt));
            tx.execute(
                "INSERT INTO wiki_chunks (scope, filename, heading, raw_excerpt, text_segmented, source_sha256, chunk_hash, section_prior)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    scope.to_key(),
                    filename.as_str(),
                    chunk.heading,
                    chunk.raw_excerpt,
                    seg,
                    sha,
                    chunk.chunk_hash,
                    chunk.section_prior,
                ],
            )?;
        }
        // Diff GC in the SAME transaction: unchanged entries retain their `chunk_hash` vectors at 0 cost,
        // while recalled, edited, or forgotten entries are atomically purged from `memory_embeddings`.
        tx.execute(
            "DELETE FROM memory_embeddings
             WHERE scope = ?1 AND source_kind = 'wiki'
               AND NOT EXISTS (
                 SELECT 1 FROM wiki_chunks wc
                 WHERE wc.scope = ?1 AND wc.chunk_hash = memory_embeddings.source_key
               )",
            params![scope.to_key()],
        )?;
        Ok(())
    }
}

pub fn parse_people_sections(md: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut current_id: Option<String> = None;
    let mut buf = Vec::new();

    for line in md.lines() {
        if let Some(rest) = line.strip_prefix("## @") {
            if let Some(id) = current_id.take() {
                map.insert(id, buf.join("\n").trim().to_string());
                buf.clear();
            }
            let actor_id = rest.split_whitespace().next().unwrap_or("").trim();
            if !actor_id.is_empty() {
                current_id = Some(actor_id.to_string());
                buf.push(line.to_string());
            }
        } else if current_id.is_some() {
            buf.push(line.to_string());
        }
    }
    if let Some(id) = current_id {
        map.insert(id, buf.join("\n").trim().to_string());
    }
    map
}

#[derive(Debug, Clone)]
pub(crate) struct WikiChunkDraft {
    pub(crate) heading: String,
    pub(crate) raw_excerpt: String,
    pub(crate) chunk_hash: String,
    pub(crate) section_prior: f64,
}

fn is_placeholder_entry(text: &str) -> bool {
    let trimmed = text
        .trim()
        .trim_start_matches(['-', '*', '•'])
        .trim()
        .to_ascii_lowercase();
    trimmed.is_empty()
        || matches!(
            trimmed.as_str(),
            "（暂无）"
                | "(暂无)"
                | "暂无"
                | "(none)"
                | "none"
                | "n/a"
                | "tbd"
                | "（待补充）"
                | "(待补充)"
        )
}

fn compute_section_prior(filename: WikiFilename, heading: &str, is_pinned: bool) -> f64 {
    if is_pinned {
        return 1.15;
    }
    if filename == WikiFilename::People {
        return 1.05;
    }
    let lower = heading.to_ascii_lowercase();
    if lower.contains("retired")
        || lower.contains("chronology")
        || lower.contains("archive")
        || heading.contains("历史")
        || heading.contains("归档")
        || heading.contains("已过期")
    {
        return 0.82;
    }
    if lower.contains("active")
        || heading.contains("当前")
        || heading.contains("核心")
        || heading.contains("进行中")
    {
        return 1.15;
    }
    1.0
}

fn make_wiki_chunk_draft(
    filename: WikiFilename,
    heading: String,
    raw_excerpt: String,
    is_pinned: bool,
) -> Option<WikiChunkDraft> {
    let trimmed = raw_excerpt.trim().to_string();
    if trimmed.is_empty() || is_placeholder_entry(&trimmed) {
        return None;
    }
    let chunk_hash = sha256_hex(&format!("{}\0{}\0{}", filename.as_str(), heading, trimmed));
    let section_prior = compute_section_prior(filename, &heading, is_pinned);
    Some(WikiChunkDraft {
        heading,
        raw_excerpt: trimmed,
        chunk_hash,
        section_prior,
    })
}

fn is_top_level_bullet(line: &str) -> bool {
    let bytes = line.as_bytes();
    if line.starts_with("- ") || line.starts_with("* ") {
        return true;
    }
    // Numbered list item like `1. ` at column 0
    let mut digits = 0usize;
    while digits < bytes.len() && bytes[digits].is_ascii_digit() {
        digits += 1;
    }
    digits > 0 && digits + 1 < bytes.len() && bytes[digits] == b'.' && bytes[digits + 1] == b' '
}

fn split_people_card_chunks(heading: &str, lines: &[&str]) -> Vec<WikiChunkDraft> {
    let meaningful: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|l| {
            let t = l.trim();
            !t.is_empty() && !t.starts_with('>') && !is_placeholder_entry(t)
        })
        .collect();
    if meaningful.is_empty() {
        return Vec::new();
    }
    let is_pinned = meaningful.iter().any(|l| {
        let lower = l.to_ascii_lowercase();
        lower.contains("<!-- pin -->") || lower.contains("<!-- /pin -->")
    });
    let full_body = meaningful.join("\n");
    // Normal `people.md` cards are bounded by MAX_PERSON_LINES=6 and stay ONE atomic chunk so
    // `## @<actor_id>` + `- 称呼: 老王` + `- 画像: ...` NEVER decouple nickname from facts!
    if full_body.chars().count() <= 600 {
        return make_wiki_chunk_draft(
            WikiFilename::People,
            heading.to_string(),
            full_body,
            is_pinned,
        )
        .into_iter()
        .collect();
    }
    // Manually edited oversized cards (>600 chars) split per bullet while prepending the `- 称呼:`
    // identity line onto every sub-chunk so nickname search & attribution remain intact.
    let name_line = meaningful
        .iter()
        .copied()
        .find(|l| {
            let t = l.trim();
            t.starts_with("- 称呼:")
                || t.starts_with("- 称呼：")
                || t.starts_with("- 昵称:")
                || t.starts_with("- 昵称：")
                || t.to_ascii_lowercase().starts_with("- name:")
        })
        .map(str::to_string);
    let mut out = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    for line in meaningful {
        if is_top_level_bullet(line) && !cur.is_empty() {
            let chunk_text = cur.join("\n");
            if let Some(d) = make_wiki_chunk_draft(
                WikiFilename::People,
                heading.to_string(),
                chunk_text,
                is_pinned,
            ) {
                out.push(d);
            }
            cur.clear();
            if let Some(nl) = &name_line
                && line.trim() != nl.trim()
            {
                cur.push(nl.clone());
            }
        }
        cur.push(line.to_string());
    }
    if !cur.is_empty()
        && let Some(d) = make_wiki_chunk_draft(
            WikiFilename::People,
            heading.to_string(),
            cur.join("\n"),
            is_pinned,
        )
    {
        out.push(d);
    }
    out
}

fn split_entry_section_chunks(
    filename: WikiFilename,
    heading: &str,
    lines: &[&str],
) -> Vec<WikiChunkDraft> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let raw_line = lines[i];
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('>') {
            i += 1;
            continue;
        }
        // Keep `<!-- pin --> ... <!-- /pin -->` blocks atomic and mark them pinned.
        if trimmed.to_ascii_lowercase().contains("<!-- pin -->") {
            let mut pin_buf = vec![raw_line];
            let mut closed = trimmed.to_ascii_lowercase().contains("<!-- /pin -->");
            i += 1;
            while !closed && i < lines.len() {
                pin_buf.push(lines[i]);
                if lines[i].to_ascii_lowercase().contains("<!-- /pin -->") {
                    closed = true;
                }
                i += 1;
            }
            if let Some(d) =
                make_wiki_chunk_draft(filename, heading.to_string(), pin_buf.join("\n"), true)
            {
                out.push(d);
            }
            continue;
        }
        // Top-level bullet entry + indented continuations
        if is_top_level_bullet(raw_line) {
            let mut entry = vec![raw_line];
            i += 1;
            while i < lines.len() {
                let next = lines[i];
                let next_trim = next.trim();
                if next_trim.is_empty()
                    || is_top_level_bullet(next)
                    || next_trim.to_ascii_lowercase().contains("<!-- pin -->")
                    || next_trim.starts_with('>')
                {
                    break;
                }
                if next.starts_with(' ') || next.starts_with('\t') {
                    entry.push(next);
                    i += 1;
                } else {
                    break;
                }
            }
            if let Some(d) =
                make_wiki_chunk_draft(filename, heading.to_string(), entry.join("\n"), false)
            {
                out.push(d);
            }
            continue;
        }
        // Non-bullet prose paragraph separated by blank lines / bullets / pin blocks
        let mut para = vec![raw_line];
        i += 1;
        while i < lines.len() {
            let next = lines[i];
            let next_trim = next.trim();
            if next_trim.is_empty()
                || is_top_level_bullet(next)
                || next_trim.to_ascii_lowercase().contains("<!-- pin -->")
                || next_trim.starts_with('>')
            {
                break;
            }
            para.push(next);
            i += 1;
        }
        if let Some(d) =
            make_wiki_chunk_draft(filename, heading.to_string(), para.join("\n"), false)
        {
            out.push(d);
        }
    }
    out
}

/// File-type-aware Markdown chunker:
/// - `people.md`: keeps each `## @<actor_id>` card whole so `- 称呼:` and facts stay bound together.
/// - `lore.md` / `timeline.md` / `INDEX.md`: splits by top-level bullet/paragraph/pin block under
///   `## Heading` (and `### Subheading` -> `Heading > Subheading`), skipping template `>` policy notes
///   and `（暂无）` placeholders.
pub(crate) fn split_markdown_chunks_for_file(
    filename: WikiFilename,
    md: &str,
) -> Vec<WikiChunkDraft> {
    let mut chunks = Vec::new();
    let mut h2 = String::new();
    let mut h3 = String::new();
    let mut in_top_preamble = true;
    let mut buf: Vec<&str> = Vec::new();

    let flush = |chunks: &mut Vec<WikiChunkDraft>,
                 h2: &str,
                 h3: &str,
                 in_preamble: bool,
                 buf: &mut Vec<&str>| {
        if buf.is_empty() {
            return;
        }
        let heading = match (h2.is_empty(), h3.is_empty()) {
            (true, true) => "top".to_string(),
            (false, true) => h2.to_string(),
            (true, false) => h3.to_string(),
            (false, false) => format!("{h2} > {h3}"),
        };
        if filename == WikiFilename::People {
            if !in_preamble && heading.starts_with('@') {
                chunks.extend(split_people_card_chunks(&heading, buf));
            }
        } else {
            // Skip pure preamble `# Title` / `>` policy lines before the first `##` section,
            // while still indexing genuine bullets/prose if a file has no `##` headings.
            chunks.extend(split_entry_section_chunks(filename, &heading, buf));
        }
        buf.clear();
    };

    for line in md.lines() {
        let trimmed = line.trim_end();
        if let Some(rest) = trimmed.strip_prefix("### ") {
            flush(&mut chunks, &h2, &h3, in_top_preamble, &mut buf);
            h3 = rest.trim().to_string();
            in_top_preamble = false;
        } else if let Some(rest) = trimmed.strip_prefix("## ") {
            flush(&mut chunks, &h2, &h3, in_top_preamble, &mut buf);
            h2 = rest.trim().to_string();
            h3.clear();
            in_top_preamble = false;
        } else if trimmed.starts_with("# ") {
            flush(&mut chunks, &h2, &h3, in_top_preamble, &mut buf);
            // Document title `# ...` is never an active memory entry
            h2.clear();
            h3.clear();
            in_top_preamble = true;
        } else {
            buf.push(trimmed);
        }
    }
    flush(&mut chunks, &h2, &h3, in_top_preamble, &mut buf);
    chunks
}

/// Strips inline mechanical provenance tags (`[fact | ...]`, `[claim | ...]`, `[opinion | ...]`)
/// and pin comments ONLY for embedding input so short Chinese entries aren't diluted by metadata.
pub fn strip_provenance_for_embedding(raw: &str) -> String {
    let without_pins = strip_pin_markers_fixed_point(raw);
    let mut out = String::with_capacity(without_pins.len());
    let chars: Vec<char> = without_pins.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '[' {
            let mut j = i + 1;
            while j < chars.len() && chars[j] != ']' && chars[j] != '\n' {
                j += 1;
            }
            if j < chars.len() && chars[j] == ']' {
                let inner: String = chars[i + 1..j].iter().collect();
                let lower = inner.trim().to_ascii_lowercase();
                let is_prov = lower.starts_with("fact")
                    || lower.starts_with("claim")
                    || lower.starts_with("opinion")
                    || lower.starts_with("ev:");
                if is_prov {
                    i = j + 1;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Formats a wiki chunk for Stage B document embedding (`"[{heading}] {clean_body}"`).
pub fn format_wiki_embed_text(heading: &str, raw_excerpt: &str) -> String {
    let clean = strip_provenance_for_embedding(raw_excerpt);
    if heading.is_empty() || heading == "top" {
        clean
    } else {
        format!("[{heading}] {clean}")
    }
}


/// Fixed-point case-insensitive stripper removing ALL `<!-- pin -->` and `<!-- /pin -->` markers
/// so nested payloads like `<!<!-- pin --><!-- /pin -->-- pin -->` can NEVER reassemble a pin tag.
fn strip_pin_markers_fixed_point(s: &str) -> String {
    let mut cur = s.to_string();
    loop {
        let lower = cur.to_ascii_lowercase();
        let mut next = String::with_capacity(cur.len());
        let mut i = 0;
        let mut removed_any = false;
        while i < cur.len() {
            if lower[i..].starts_with("<!-- pin -->") {
                i += "<!-- pin -->".len();
                removed_any = true;
            } else if lower[i..].starts_with("<!-- /pin -->") {
                i += "<!-- /pin -->".len();
                removed_any = true;
            } else if let Some(ch) = cur[i..].chars().next() {
                next.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
        }
        cur = next;
        if !removed_any {
            break;
        }
    }
    cur
}

/// Zero-trust `<!-- pin -->` reassembly:
/// 1. Extracts all human-authored `<!-- pin -->...<!-- /pin -->` blocks from `old_md`
///    (skipping past any malformed unclosed `<!-- pin -->` without losing subsequent valid pins).
/// 2. Replaces verbatim matches of `old_pins` in `new_md` with unique random UUID placeholders.
/// 3. Runs a fixed-point loop stripping ALL remaining `<!-- pin -->` and `<!-- /pin -->` markers
///    (mathematically prevents nested or stray marker forgery of immortal pins!).
/// 4. Restores UUID placeholders verbatim and re-attaches any dropped `old_pins`.
pub fn preserve_pin_blocks(old_md: &str, new_md: &str) -> String {
    let mut old_pins: Vec<String> = Vec::new();
    let mut rest = old_md;
    while let Some(start) = rest.find("<!-- pin -->") {
        let after_start = &rest[start..];
        if let Some(end_rel) = after_start.find("<!-- /pin -->") {
            let block = &after_start[..end_rel + "<!-- /pin -->".len()];
            old_pins.push(block.to_string());
            rest = &after_start[end_rel + "<!-- /pin -->".len()..];
        } else {
            // Advance past malformed unclosed marker instead of breaking so later valid pins survive
            rest = &after_start["<!-- pin -->".len()..];
        }
    }

    // Protect verbatim pre-existing human pin blocks with unique per-call UUID tokens
    let mut protected = new_md.to_string();
    let mut placeholders: Vec<(String, String)> = Vec::with_capacity(old_pins.len());
    for (idx, pin) in old_pins.iter().enumerate() {
        let token = format!(
            "__JM_VERIFIED_PIN_{}_{}__",
            uuid::Uuid::new_v4().simple(),
            idx
        );
        if protected.contains(pin.as_str()) {
            protected = protected.replace(pin.as_str(), &token);
            placeholders.push((token, pin.clone()));
        }
    }

    // Strip ALL non-verified pin markers to fixed point (blocks nested `<!<!-- pin -->-- pin -->` exploits!)
    let mut sanitized_new = strip_pin_markers_fixed_point(&protected);

    // Restore verified human pins verbatim
    for (token, pin) in &placeholders {
        sanitized_new = sanitized_new.replace(token.as_str(), pin.as_str());
    }

    let missing_pins: Vec<&String> = old_pins
        .iter()
        .filter(|block| !sanitized_new.contains(block.as_str()))
        .collect();
    if missing_pins.is_empty() {
        sanitized_new
    } else {
        let joined: Vec<&str> = missing_pins.iter().map(|s| s.as_str()).collect();
        format!("{}\n\n{}\n", sanitized_new.trim_end(), joined.join("\n"))
    }
}

/// Extracts `ev:<seq[,seq2,...]>` citations with strict leading word-boundary checks
/// so `dev:1` or `prev:1` are NEVER misparsed as `ev:1`.
pub fn extract_ev_refs(md: &str) -> Vec<i64> {
    let mut out = Vec::new();
    let bytes = md.as_bytes();
    let mut i = 0;
    while i + 3 < bytes.len() {
        let valid_boundary =
            i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if valid_boundary && &bytes[i..i + 3] == b"ev:" {
            let mut j = i + 3;
            while j < bytes.len() && (bytes[j].is_ascii_digit() || bytes[j] == b',') {
                j += 1;
            }
            if let Ok(slice) = std::str::from_utf8(&bytes[i + 3..j]) {
                for part in slice.split(',') {
                    if let Ok(seq) = part.parse::<i64>() {
                        out.push(seq);
                    }
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

