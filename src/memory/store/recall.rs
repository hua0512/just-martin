use super::*;

impl ScopedMemoryStore {
    /// Backward-compatible convenience entry point using default unfiltered FTS5 recall.
    pub fn recall(
        &self,
        active_scope: &ActiveScope,
        query: &str,
        as_of_seq: Option<i64>,
        limit: usize,
    ) -> Result<RecallResult, MemoryError> {
        let q = RecallQuery {
            primary_text: query.to_string(),
            ..Default::default()
        };
        self.recall_with_options(
            active_scope,
            &q,
            &RecallFilter::default(),
            None,
            as_of_seq,
            limit,
        )
    }

    /// Production retrieval path supporting:
    /// - Caller-aware deduplication (`RecallFilter`: `Zone4Prompt` vs `StandaloneTool`)
    /// - Stopword-filtered, prioritized 24-term FTS5 queries with conditional context expansion
    /// - Optional Stage B pure-Rust `i8` cosine scan + gated RRF + `section_prior` + event recency prior
    /// - Strict `as_of_seq` historical isolation (NEVER reads live `memory_embeddings` on replays!)
    pub fn recall_with_options(
        &self,
        active_scope: &ActiveScope,
        query: &RecallQuery,
        filter: &RecallFilter,
        dense_query: Option<&DenseQueryVector>,
        as_of_seq: Option<i64>,
        limit: usize,
    ) -> Result<RecallResult, MemoryError> {
        if limit == 0 {
            return Ok(RecallResult::default());
        }
        if as_of_seq.is_none() {
            let _ = self.sync_disk_wiki(&MemoryScope::SelfPublic);
            let _ = self.sync_disk_wiki(&active_scope.as_memory_scope());
            if self.firewall.is_verified_owner_private_scope(active_scope) {
                let _ = self.sync_disk_wiki(&MemoryScope::OwnerCanonical);
            }
            let _ = self.sync_knowledge_for_scope(active_scope, &filter.mounted_knowledge_packs);
        }

        let lexical_terms = self.extract_prioritized_query_terms(query);
        let fts_expr = build_fts_or_expr_from_terms(&lexical_terms);
        // On historical `as_of_seq` replays, live `memory_embeddings` MUST NEVER be read (prevents time-travel leakage!).
        let effective_dense = if as_of_seq.is_some() {
            None
        } else {
            dense_query
        };
        if fts_expr.is_empty() && effective_dense.is_none() {
            return Ok(RecallResult::default());
        }

        let allowed: Vec<String> = self
            .firewall
            .allowed_read_scopes(active_scope)
            .into_iter()
            .map(|s| s.to_key())
            .collect();
        self.with_read_conn(|conn| {
        let max_seq = as_of_seq.unwrap_or(i64::MAX);
        let s0 = allowed.first().cloned().unwrap_or_default();
        let s1 = allowed.get(1).cloned().unwrap_or_else(|| s0.clone());
        let s2 = allowed.get(2).cloned().unwrap_or_else(|| s1.clone());
        let ref_ts = query.reference_ts.unwrap_or_else(now_epoch_ms);

        let excluded_people: HashSet<&str> = filter
            .exclude_people_actor_ids
            .iter()
            .map(String::as_str)
            .collect();

        let wiki_allowed = |filename: &str, heading: &str| -> bool {
            if filter.exclude_index_md && filename == "INDEX.md" {
                return false;
            }
            if filename == "people.md" && !excluded_people.is_empty() {
                let actor_key = heading
                    .split(" > ")
                    .next()
                    .unwrap_or(heading)
                    .trim()
                    .trim_start_matches('@');
                if excluded_people.contains(actor_key) {
                    return false;
                }
            }
            true
        };

        let wiki_chunks = if let Some(seq_cap) = as_of_seq {
            // Historical point-in-time recall: read ONLY snapshots with `at_seq <= seq_cap` (zero time-travel leakage!)
            if lexical_terms.is_empty() {
                Vec::new()
            } else {
                let mut snap_stmt = conn.prepare(
                    "SELECT s.filename, b.content
                     FROM wiki_snapshots s
                     JOIN wiki_blobs b ON b.sha256 = s.sha256
                     WHERE s.scope IN (?1, ?2, ?3)
                       AND b.redacted_at IS NULL
                       AND s.at_seq = (
                           SELECT MAX(s2.at_seq)
                           FROM wiki_snapshots s2
                           WHERE s2.scope = s.scope AND s2.filename = s.filename AND s2.at_seq <= ?4
                       )",
                )?;
                let snaps: Vec<(String, String)> = snap_stmt
                    .query_map(params![s0, s1, s2, seq_cap], |r| Ok((r.get(0)?, r.get(1)?)))?
                    .collect::<Result<Vec<_>, _>>()?;
                let mut scored: Vec<(f64, WikiChunkHit)> = Vec::new();
                for (fname, content) in snaps {
                    let Some(wf) = WikiFilename::from_str_name(&fname) else {
                        continue;
                    };
                    for chunk in split_markdown_chunks_for_file(wf, &content) {
                        if !wiki_allowed(&fname, &chunk.heading) {
                            continue;
                        }
                        let hay = format!("{} {}", chunk.heading, chunk.raw_excerpt).to_lowercase();
                        let hits = lexical_terms
                            .iter()
                            .filter(|t| hay.contains(t.as_str()))
                            .count();
                        if hits > 0 {
                            let score = (hits as f64) * chunk.section_prior;
                            scored.push((
                                score,
                                WikiChunkHit {
                                    filename: fname.clone(),
                                    heading: chunk.heading,
                                    excerpt: chunk.raw_excerpt,
                                },
                            ));
                        }
                    }
                }
                scored.sort_by(|a, b| b.0.total_cmp(&a.0));
                scored.into_iter().take(limit).map(|(_, h)| h).collect()
            }
        } else {
            struct WikiCandidate {
                hit: WikiChunkHit,
                section_prior: f64,
                lex_rank: Option<usize>,
                s_lex: f64,
                sem_rank: Option<usize>,
                s_sem: f64,
            }
            struct RawScoredChunk {
                score: f64,
                is_kb: bool,
                scope_k: String,
                filename: String,
                heading: String,
                excerpt: String,
                chunk_hash: String,
                section_prior: f64,
            }

            let kb_scopes = crate::memory::v2_store::collect_knowledge_scope_keys(
                active_scope,
                &filter.mounted_knowledge_packs,
            );
            let mut by_key: HashMap<(bool, String, String), WikiCandidate> = HashMap::new();

            // 1. Lexical FTS5 channel (Top-15 merged across `wiki_chunks` + read-only `knowledge_chunks`)
            if !fts_expr.is_empty() {
                let mut raw_lex: Vec<RawScoredChunk> = Vec::new();
                let mut seen_lex: HashSet<(bool, String, String)> = HashSet::new();

                let mut wiki_stmt = conn.prepare(
                    "SELECT wc.scope, wc.filename, wc.heading, wc.raw_excerpt, wc.chunk_hash, wc.section_prior, bm25(wiki_chunks_fts)
                     FROM wiki_chunks_fts fts
                     JOIN wiki_chunks wc ON wc.chunk_id = fts.rowid
                     WHERE wiki_chunks_fts MATCH ?1
                       AND wc.scope IN (?2, ?3, ?4)
                     ORDER BY bm25(wiki_chunks_fts)
                     LIMIT 32",
                )?;
                let rows = wiki_stmt.query_map(params![fts_expr, s0, s1, s2], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, f64>(5)?,
                        r.get::<_, f64>(6)?,
                    ))
                })?;
                for row in rows {
                    let (scope_k, filename, heading, excerpt, chunk_hash, section_prior, bm25_raw) =
                        row?;
                    if !wiki_allowed(&filename, &heading) {
                        continue;
                    }
                    let dedup_key = (false, scope_k.clone(), chunk_hash.clone());
                    if !seen_lex.insert(dedup_key) {
                        continue;
                    }
                    raw_lex.push(RawScoredChunk {
                        score: bm25_raw.abs(),
                        is_kb: false,
                        scope_k,
                        filename,
                        heading,
                        excerpt,
                        chunk_hash,
                        section_prior,
                    });
                }

                for kb_row in crate::memory::v2_store::query_knowledge_lexical_in_conn(
                    conn, &fts_expr, &kb_scopes, 24,
                )? {
                    let dedup_key = (true, kb_row.scope.clone(), kb_row.chunk_hash.clone());
                    if !seen_lex.insert(dedup_key) {
                        continue;
                    }
                    raw_lex.push(RawScoredChunk {
                        score: kb_row.bm25_abs,
                        is_kb: true,
                        scope_k: kb_row.scope,
                        filename: kb_row.display_filename,
                        heading: kb_row.heading,
                        excerpt: kb_row.raw_excerpt,
                        chunk_hash: kb_row.chunk_hash,
                        section_prior: kb_row.section_prior,
                    });
                }

                raw_lex.sort_by(|a, b| b.score.total_cmp(&a.score));
                for (idx, item) in raw_lex.into_iter().take(15).enumerate() {
                    let lex_rank = idx + 1;
                    let s_lex = item.score / (item.score + 4.0);
                    by_key.insert(
                        (item.is_kb, item.scope_k, item.chunk_hash),
                        WikiCandidate {
                            hit: WikiChunkHit {
                                filename: item.filename,
                                heading: item.heading,
                                excerpt: item.excerpt,
                            },
                            section_prior: item.section_prior,
                            lex_rank: Some(lex_rank),
                            s_lex,
                            sem_rank: None,
                            s_sem: 0.0,
                        },
                    );
                }
            }

            // 2. Semantic i8 cosine channel (Stage B: gated by per-profile `min_cosine` BEFORE fusion!)
            if let Some(dq) = effective_dense {
                let mut sem_hits: Vec<RawScoredChunk> = Vec::new();
                let mut seen_sem: HashSet<(bool, String, String)> = HashSet::new();

                let mut sem_stmt = conn.prepare(
                    "SELECT wc.scope, wc.filename, wc.heading, wc.raw_excerpt, wc.chunk_hash, wc.section_prior, me.vec_i8
                     FROM memory_embeddings me
                     JOIN wiki_chunks wc
                       ON wc.scope = me.scope AND wc.chunk_hash = me.source_key
                     WHERE me.source_kind = 'wiki'
                       AND me.scope IN (?1, ?2, ?3)
                       AND me.model_fingerprint = ?4",
                )?;
                let rows =
                    sem_stmt.query_map(params![s0, s1, s2, dq.model_fingerprint.as_str()], |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?,
                            r.get::<_, String>(4)?,
                            r.get::<_, f64>(5)?,
                            r.get::<_, Vec<u8>>(6)?,
                        ))
                    })?;
                for row in rows {
                    let (scope_k, filename, heading, excerpt, chunk_hash, section_prior, blob) =
                        row?;
                    if !wiki_allowed(&filename, &heading) {
                        continue;
                    }
                    let key = (false, scope_k.clone(), chunk_hash.clone());
                    if !seen_sem.insert(key) {
                        continue;
                    }
                    if let Some(cos) = cosine_i8_unit(&blob, &dq.vector)
                        && cos >= dq.min_cosine
                    {
                        sem_hits.push(RawScoredChunk {
                            score: cos as f64,
                            is_kb: false,
                            scope_k,
                            filename,
                            heading,
                            excerpt,
                            chunk_hash,
                            section_prior,
                        });
                    }
                }

                for kb_row in crate::memory::v2_store::query_knowledge_semantic_in_conn(
                    conn,
                    &kb_scopes,
                    &dq.model_fingerprint,
                )? {
                    let key = (true, kb_row.scope.clone(), kb_row.chunk_hash.clone());
                    if !seen_sem.insert(key) {
                        continue;
                    }
                    if let Some(cos) = cosine_i8_unit(&kb_row.vec_i8, &dq.vector)
                        && cos >= dq.min_cosine
                    {
                        sem_hits.push(RawScoredChunk {
                            score: cos as f64,
                            is_kb: true,
                            scope_k: kb_row.scope,
                            filename: kb_row.display_filename,
                            heading: kb_row.heading,
                            excerpt: kb_row.raw_excerpt,
                            chunk_hash: kb_row.chunk_hash,
                            section_prior: kb_row.section_prior,
                        });
                    }
                }

                sem_hits.sort_by(|a, b| b.score.total_cmp(&a.score));
                let denom = (1.0 - dq.min_cosine as f64).max(1e-6);
                for (idx, item) in sem_hits.into_iter().take(15).enumerate() {
                    let sem_rank = idx + 1;
                    let s_sem = ((item.score - dq.min_cosine as f64) / denom).clamp(0.0, 1.0);
                    let dedup_key = (item.is_kb, item.scope_k, item.chunk_hash);
                    by_key
                        .entry(dedup_key)
                        .and_modify(|cand| {
                            cand.sem_rank = Some(sem_rank);
                            cand.s_sem = s_sem;
                        })
                        .or_insert(WikiCandidate {
                            hit: WikiChunkHit {
                                filename: item.filename,
                                heading: item.heading,
                                excerpt: item.excerpt,
                            },
                            section_prior: item.section_prior,
                            lex_rank: None,
                            s_lex: 0.0,
                            sem_rank: Some(sem_rank),
                            s_sem,
                        });
                }
            }

            // 3. Gated RRF + score multiplier + structural prior
            let mut ranked: Vec<(f64, WikiChunkHit)> = by_key
                .into_values()
                .map(|c| {
                    let r_lex = c.lex_rank.map(|r| 1.0 / (60.0 + r as f64)).unwrap_or(0.0);
                    let r_sem = c.sem_rank.map(|r| 1.0 / (60.0 + r as f64)).unwrap_or(0.0);
                    let score =
                        (r_lex + r_sem) * (1.0 + 0.5 * c.s_lex.max(c.s_sem)) * c.section_prior;
                    (score, c.hit)
                })
                .collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
            ranked.into_iter().take(limit).map(|(_, h)| h).collect()
        };

        let excluded_seqs: HashSet<i64> = filter.exclude_event_seqs.iter().copied().collect();
        let excluded_event_ids: HashSet<&str> = filter
            .exclude_event_ids
            .iter()
            .map(String::as_str)
            .collect();

        let transcript_excerpts = if fts_expr.is_empty() {
            Vec::new()
        } else {
            let mut ev_stmt = conn.prepare(
                "SELECT e.seq, e.event_id, e.ts, e.actor_id, COALESCE(e.actor_name, e.actor_id), e.trust_tier, e.text_content, e.payload_json, e.reply_to_id,
                        CASE WHEN e.reply_to_id IS NOT NULL AND (
                            EXISTS(SELECT 1 FROM events r WHERE r.scope = e.scope AND r.event_id = e.reply_to_id AND r.recalled_at IS NOT NULL)
                            OR EXISTS(SELECT 1 FROM recall_tombstones rt WHERE rt.scope = e.scope AND rt.event_id = e.reply_to_id)
                        ) THEN 1 ELSE 0 END,
                        bm25(events_fts)
                 FROM events_fts fts
                 JOIN events e ON e.seq = fts.rowid
                 WHERE events_fts MATCH ?1
                   AND e.scope = ?2
                   AND e.seq <= ?3
                   AND e.recalled_at IS NULL
                   AND (e.text_content IS NOT NULL OR (e.event_type = 'message' AND e.payload_json != '{}' AND e.payload_json != ''))
                 ORDER BY bm25(events_fts)
                 LIMIT 32",
            )?;
            let mut scored_events: Vec<(f64, TranscriptHit)> = Vec::new();
            let mut rank = 0usize;
            let rows =
                ev_stmt.query_map(params![fts_expr, active_scope.to_key(), max_seq], |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, Option<String>>(6)?,
                        r.get::<_, String>(7)?,
                        r.get::<_, Option<String>>(8)?,
                        r.get::<_, i64>(9)?,
                        r.get::<_, f64>(10)?,
                    ))
                })?;
            for row in rows {
                let (
                    seq,
                    event_id,
                    ts,
                    actor_id,
                    actor_name,
                    trust_tier,
                    text_opt,
                    payload_json,
                    reply_to_id,
                    reply_recalled,
                    bm25_raw,
                ) = row?;
                if filter
                    .exclude_events_from_seq
                    .is_some_and(|start| seq >= start)
                    || excluded_seqs.contains(&seq)
                    || excluded_event_ids.contains(event_id.as_str())
                    || filter.after_ms.is_some_and(|after| ts < after)
                    || filter.before_ms.is_some_and(|before| ts > before)
                {
                    continue;
                }
                let (atts, mut rc, fc, _) = parse_rich_payload(&payload_json);
                let is_forwarded = fc.is_some();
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
                    render_event_plain_summary(text_opt.as_deref(), &atts, rc.as_ref(), fc.as_ref())
                };
                let Some(text) = rendered else {
                    continue;
                };
                rank += 1;
                let bm25_abs = bm25_raw.abs();
                let s_lex = bm25_abs / (bm25_abs + 4.0);
                let age_days = ((ref_ts.saturating_sub(ts)).max(0) as f64) / 86_400_000.0;
                let recency_prior = (0.85 + 0.15 * (-age_days / 14.0).exp()).clamp(0.85, 1.0);
                let score = (1.0 / (60.0 + rank as f64)) * (1.0 + 0.5 * s_lex) * recency_prior;
                scored_events.push((
                    score,
                    TranscriptHit {
                        seq,
                        event_id,
                        ts,
                        actor_id,
                        actor_name,
                        trust_tier,
                        is_forwarded,
                        text,
                    },
                ));
                if rank >= 15 {
                    break;
                }
            }
            scored_events.sort_by(|a, b| b.0.total_cmp(&a.0));
            scored_events
                .into_iter()
                .take(limit)
                .map(|(_, h)| h)
                .collect()
        };

        Ok(RecallResult {
            wiki_chunks,
            transcript_excerpts,
        })
        })
    }

    fn extract_prioritized_query_terms(&self, query: &RecallQuery) -> Vec<String> {
        let primary_clean = strip_mentions(&query.primary_text);
        let primary_seg = self.segment_text(&primary_clean);
        let speaker_seg = if query.speaker_names.is_empty() {
            String::new()
        } else {
            self.segment_text(&query.speaker_names.join(" "))
        };
        let context_seg =
            if !query.recent_context.is_empty() && should_expand_context(&query.primary_text) {
                self.segment_text(&query.recent_context.join(" "))
            } else {
                String::new()
            };
        build_prioritized_query_terms(&primary_seg, &speaker_seg, &context_seg)
    }

    /// Computes the exact starting `seq` of the active Zone 3 transcript window so `Zone4Prompt`
    /// recall excludes all events already visible in Zone 3 (preventing Stage 0.1→0.3 self-recall echo).
    pub fn zone3_window_start_seq(
        &self,
        active_scope: &ActiveScope,
        step_cap: usize,
        as_of_seq: Option<i64>,
    ) -> Result<Option<i64>, MemoryError> {
        self.with_read_conn(|conn| {
            let max_seq = as_of_seq.unwrap_or(i64::MAX);
            let cap = step_cap.max(1);
            let anchor_seq: i64 = conn
                .query_row(
                    "SELECT COALESCE(MAX(seq), 0) FROM events
                     WHERE scope = ?1 AND seq <= ?2 AND event_type = 'compaction'",
                    params![active_scope.to_key(), max_seq],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            let total: usize = conn
                .query_row(
                    "SELECT COUNT(*) FROM events
                     WHERE scope = ?1 AND seq >= ?2 AND seq <= ?3 AND recalled_at IS NULL
                       AND event_type IN ('message', 'poke', 'member_join', 'bot_reply', 'bot_followup', 'external_self_msg', 'compaction', 'worker_fold')
                       AND (text_content IS NOT NULL OR (event_type = 'message' AND payload_json != '{}' AND payload_json != ''))",
                    params![active_scope.to_key(), anchor_seq, max_seq],
                    |r| r.get::<_, i64>(0),
                )
                .unwrap_or(0)
                .max(0) as usize;
            if total == 0 {
                return Ok(None);
            }
            let step = ((cap * 2) / 3).max(1);
            let offset = if total > cap {
                ((total - cap - 1) / step + 1) * step
            } else {
                0
            };
            let start_seq: Option<i64> = conn
                .query_row(
                    "SELECT seq FROM events
                     WHERE scope = ?1 AND seq >= ?2 AND seq <= ?3 AND recalled_at IS NULL
                       AND event_type IN ('message', 'poke', 'member_join', 'bot_reply', 'bot_followup', 'external_self_msg', 'compaction', 'worker_fold')
                       AND (text_content IS NOT NULL OR (event_type = 'message' AND payload_json != '{}' AND payload_json != ''))
                     ORDER BY seq ASC LIMIT 1 OFFSET ?4",
                    params![active_scope.to_key(), anchor_seq, max_seq, offset as i64],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(start_seq)
        })
    }

    /// Resolves a fresh cold-start Zone 3 anchor `(anchor_seq, initial_day_marker)` covering up to
    /// `cold_cap` recent visible slots since the latest `compaction` (RFC-0005 §2.3).
    pub fn resolve_zone3_cold_anchor_seq(
        &self,
        active_scope: &ActiveScope,
        cold_cap: usize,
        as_of_seq: Option<i64>,
        tz_offset_hours: Option<i8>,
    ) -> Result<Option<(i64, Option<String>)>, MemoryError> {
        self.with_read_conn(|conn| {
            let max_seq = as_of_seq.unwrap_or(i64::MAX);
            let cap = cold_cap.max(1) as i64;
            let comp_seq: i64 = conn
                .query_row(
                    "SELECT COALESCE(MAX(seq), 0) FROM events
                     WHERE scope = ?1 AND seq <= ?2 AND event_type = 'compaction'",
                    params![active_scope.to_key(), max_seq],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            let mut stmt = conn.prepare(
                "SELECT seq, ts FROM events
                 WHERE scope = ?1 AND seq >= ?2 AND seq <= ?3 AND recalled_at IS NULL
                   AND event_type IN ('message', 'poke', 'member_join', 'bot_reply', 'bot_followup', 'external_self_msg', 'compaction', 'worker_fold')
                   AND (text_content IS NOT NULL OR (event_type = 'message' AND payload_json != '{}' AND payload_json != ''))
                 ORDER BY seq DESC
                 LIMIT ?4",
            )?;
            let mut oldest: Option<(i64, i64)> = None;
            let rows = stmt.query_map(params![active_scope.to_key(), comp_seq, max_seq, cap], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            })?;
            for row in rows {
                oldest = Some(row?);
            }
            Ok(oldest.map(|(seq, ts)| (seq, format_compact_date_md(ts, tz_offset_hours))))
        })
    }

    /// Counts visible slots since a frozen `anchor_seq` and returns `(slot_count, latest_compaction_seq)`
    /// so warm cache epochs roll over cleanly once `slot_count > zone3_warm_step_cap` or a new
    /// compaction lands.
    pub fn count_zone3_visible_slots_since(
        &self,
        active_scope: &ActiveScope,
        anchor_seq: i64,
        as_of_seq: Option<i64>,
    ) -> Result<(usize, i64), MemoryError> {
        self.with_read_conn(|conn| {
            let max_seq = as_of_seq.unwrap_or(i64::MAX);
            let latest_comp: i64 = conn
                .query_row(
                    "SELECT COALESCE(MAX(seq), 0) FROM events
                     WHERE scope = ?1 AND seq <= ?2 AND event_type = 'compaction'",
                    params![active_scope.to_key(), max_seq],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            let count: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM events
                     WHERE scope = ?1 AND seq >= ?2 AND seq <= ?3 AND recalled_at IS NULL
                       AND event_type IN ('message', 'poke', 'member_join', 'bot_reply', 'bot_followup', 'external_self_msg', 'compaction', 'worker_fold')
                       AND (text_content IS NOT NULL OR (event_type = 'message' AND payload_json != '{}' AND payload_json != ''))",
                    params![active_scope.to_key(), anchor_seq, max_seq],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            Ok((count.max(0) as usize, latest_comp))
        })
    }

    /// Loads up to `limit` compact prior turns strictly BEFORE `before_seq_exclusive` (bounded by
    /// `as_of_seq`), used for conditional context expansion on short or anaphoric recall queries.
    pub fn load_recent_context_snippets(
        &self,
        active_scope: &ActiveScope,
        before_seq_exclusive: Option<i64>,
        as_of_seq: Option<i64>,
        limit: usize,
    ) -> Result<Vec<String>, MemoryError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        self.with_read_conn(|conn| {
            let upper = match (before_seq_exclusive, as_of_seq) {
                (Some(b), Some(a)) => b.saturating_sub(1).min(a),
                (Some(b), None) => b.saturating_sub(1),
                (None, Some(a)) => a,
                (None, None) => i64::MAX,
            };
            if upper <= 0 {
                return Ok(Vec::new());
            }
            let mut stmt = conn.prepare(
                "SELECT COALESCE(actor_name, actor_id), text_content
                 FROM events
                 WHERE scope = ?1 AND seq <= ?2 AND recalled_at IS NULL
                   AND event_type IN ('message', 'bot_reply', 'bot_followup', 'external_self_msg')
                   AND text_content IS NOT NULL AND TRIM(text_content) != ''
                 ORDER BY seq DESC
                 LIMIT ?3",
            )?;
            let mut rows: Vec<String> = stmt
                .query_map(params![active_scope.to_key(), upper, limit as i64], |r| {
                    let actor: String = r.get(0)?;
                    let text: String = r.get(1)?;
                    let compact: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
                    let clipped: String = compact.chars().take(60).collect();
                    Ok(format!("{actor}: {clipped}"))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            rows.reverse();
            Ok(rows)
        })
    }
}

/// True when the current message is brief (`< 12` chars after stripping `@mentions`) or contains
/// anaphoric/back-reference expressions needing recent 2–3 turn context expansion.
pub fn should_expand_context(primary_text: &str) -> bool {
    let cleaned = strip_mentions(primary_text);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.chars().count() < 12 {
        return true;
    }
    const ZH_ANAPHORA: &[&str] = &[
        "他",
        "她",
        "它",
        "那个",
        "那家",
        "那次",
        "那事",
        "这事",
        "这个",
        "刚才",
        "上次",
        "之前",
        "以前",
        "后来",
        "怎么样",
        "怎么了",
        "来着",
    ];
    if ZH_ANAPHORA.iter().any(|p| trimmed.contains(p)) {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    const EN_ANAPHORA: &[&str] = &[
        "it", "that", "this", "they", "them", "he", "she", "earlier", "last", "before", "previous",
    ];
    lower
        .split(|c: char| !c.is_ascii_alphabetic())
        .any(|w| EN_ANAPHORA.contains(&w))
}

/// Formats a bounded (`<= 300` chars) semantic query for Stage B Query Embedding.
pub fn format_dense_recall_query(query: &RecallQuery) -> String {
    let primary = strip_mentions(&query.primary_text);
    let primary_compact: String = primary.split_whitespace().collect::<Vec<_>>().join(" ");
    let speaker_prefix = query
        .speaker_names
        .first()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| format!("{s}: "))
        .unwrap_or_default();
    if should_expand_context(&query.primary_text) && !query.recent_context.is_empty() {
        let ctx_joined = query.recent_context.join(" | ");
        let ctx_clip: String = ctx_joined.chars().take(120).collect();
        let cur_clip: String = primary_compact.chars().take(160).collect();
        let combined = format!("[上文] {ctx_clip}\n[当前] {speaker_prefix}{cur_clip}");
        combined.chars().take(300).collect()
    } else {
        let combined = format!("{speaker_prefix}{primary_compact}");
        combined.chars().take(300).collect()
    }
}

/// Replaces every `@name` token with a space.
pub(crate) fn strip_mentions(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '@'
            && (i == 0 || chars[i - 1].is_whitespace() || chars[i - 1].is_ascii_punctuation())
        {
            i += 1;
            while i < chars.len()
                && !chars[i].is_whitespace()
                && !matches!(
                    chars[i],
                    ',' | '.' | '!' | '?' | '，' | '。' | '！' | '？' | ':' | '：' | ';' | '；'
                )
            {
                i += 1;
            }
            out.push(' ');
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn is_query_stopword(term: &str) -> bool {
    const STOPWORDS: &[&str] = &[
        // Chinese high-frequency filler & particles
        "你",
        "我",
        "他",
        "她",
        "它",
        "们",
        "你们",
        "我们",
        "他们",
        "她们",
        "的",
        "了",
        "吗",
        "呢",
        "吧",
        "啊",
        "哦",
        "哈",
        "哈哈",
        "哈哈哈",
        "嗯",
        "呀",
        "啦",
        "嘛",
        "哇",
        "哎",
        "在",
        "是",
        "有",
        "没",
        "没有",
        "不",
        "不是",
        "就",
        "都",
        "也",
        "很",
        "还",
        "又",
        "再",
        "这",
        "那",
        "这个",
        "那个",
        "这些",
        "那些",
        "这里",
        "那里",
        "什么",
        "啥",
        "怎么",
        "怎样",
        "为什么",
        "为啥",
        "哪里",
        "哪儿",
        "谁",
        "多少",
        "几个",
        "来着",
        "记得",
        "上次",
        "之前",
        "以前",
        "刚才",
        "一下",
        "一点",
        "可以",
        "能",
        "不能",
        "帮",
        "帮我",
        "请问",
        "谢谢",
        "感谢",
        "好的",
        "好",
        "行",
        "对",
        "嗯嗯",
        "就是",
        "然后",
        "但是",
        "不过",
        "因为",
        "所以",
        "如果",
        "虽然",
        "但是",
        "跟",
        "和",
        "与",
        "把",
        "被",
        "给",
        "让",
        "说",
        "说的",
        "说话",
        "问",
        "问下",
        "聊聊",
        "看看",
        "群里",
        "大家",
        "觉得",
        "好像",
        "应该",
        "可能",
        "大概",
        "已经",
        "正在",
        "现在",
        "今天",
        // English high-frequency stopwords
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "to",
        "of",
        "and",
        "or",
        "in",
        "on",
        "at",
        "for",
        "with",
        "as",
        "by",
        "from",
        "about",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "i",
        "me",
        "my",
        "you",
        "your",
        "we",
        "our",
        "they",
        "them",
        "their",
        "he",
        "him",
        "his",
        "she",
        "her",
        "what",
        "when",
        "where",
        "who",
        "why",
        "how",
        "do",
        "did",
        "does",
        "can",
        "could",
        "would",
        "should",
        "will",
        "just",
        "very",
        "really",
        "please",
        "thanks",
        "remember",
        "recall",
        "last",
        "time",
        "earlier",
        "before",
    ];
    STOPWORDS.contains(&term)
}

const MAX_FTS_QUERY_TERMS: usize = 24;

/// Builds prioritized, stopword-filtered, deduplicated query terms:
/// 1. Primary frame content words first (never evicted by preamble/context fillers!)
/// 2. Active/primary speaker names second
/// 3. Conditional recent context words last
///
/// Falls back to unfiltered raw primary tokens only if stopword filtering empties everything.
fn build_prioritized_query_terms(
    primary_seg: &str,
    speaker_seg: &str,
    context_seg: &str,
) -> Vec<String> {
    let mut terms: Vec<String> = Vec::with_capacity(MAX_FTS_QUERY_TERMS);
    let mut seen: HashSet<String> = HashSet::new();

    let push_segment =
        |seg: &str, filter_stops: bool, terms: &mut Vec<String>, seen: &mut HashSet<String>| {
            for raw in seg.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
                if terms.len() >= MAX_FTS_QUERY_TERMS {
                    break;
                }
                if raw.is_empty() {
                    continue;
                }
                let lower = raw.to_lowercase();
                // Skip single ASCII letters/digits that add only noise unless unfiltered fallback
                if filter_stops && lower.is_ascii() && lower.len() == 1 {
                    continue;
                }
                if filter_stops && is_query_stopword(&lower) {
                    continue;
                }
                if seen.insert(lower.clone()) {
                    terms.push(lower);
                }
            }
        };

    push_segment(primary_seg, true, &mut terms, &mut seen);
    push_segment(speaker_seg, true, &mut terms, &mut seen);
    push_segment(context_seg, true, &mut terms, &mut seen);

    if terms.is_empty() {
        push_segment(primary_seg, false, &mut terms, &mut seen);
        push_segment(speaker_seg, false, &mut terms, &mut seen);
    }
    terms
}

fn build_fts_or_expr_from_terms(terms: &[String]) -> String {
    terms
        .iter()
        .map(|w| format!("\"{w}\""))
        .collect::<Vec<_>>()
        .join(" OR ")
}
