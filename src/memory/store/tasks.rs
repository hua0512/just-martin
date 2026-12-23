use super::*;

const TURN_TRACE_TTL_MS: i64 = 7 * 24 * 3_600 * 1_000;
const TURN_TRACE_MAX_PER_SCOPE: i64 = 500;

/// Structured per-turn observability trace stored in bounded SQLite `turn_traces` (RFC-0005 §2.4).
/// Contains zero raw secrets and is atomically scrubbed by `tombstone_recall`.
#[derive(Debug, Clone)]
pub struct TurnTraceRecord {
    pub trace_id: String,
    pub ts: i64,
    pub scope: String,
    pub frame_id: String,
    pub primary_event_id: String,
    pub source_event_ids: Vec<String>,
    pub gate_action: String,
    pub model_action: String,
    pub gate_prob: f64,
    pub gate_entropy: f64,
    pub downgrade_reason: Option<String>,
    pub decision_provider: String,
    pub decision_latency_ms: u64,
    pub llm_profile: Option<String>,
    pub zone1_chars: usize,
    pub zone2_chars: usize,
    pub zone3_chars: usize,
    pub zone4_chars: usize,
    pub input_tokens: u32,
    pub cached_tokens: u32,
    pub output_tokens: u32,
    pub lore_hits: Vec<String>,
    pub jargon_hits: Vec<String>,
    pub fact_hits: Vec<String>,
    pub tools: Vec<String>,
}

/// Read-only projection of a `turn_traces` row returned to the WebUI Trace Drawer.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TurnTraceRow {
    pub trace_id: String,
    pub ts: i64,
    pub scope: String,
    pub frame_id: String,
    pub primary_event_id: String,
    pub gate_action: String,
    pub model_action: String,
    pub gate_prob: f64,
    pub gate_entropy: f64,
    pub downgrade_reason: Option<String>,
    pub decision_provider: String,
    pub decision_latency_ms: u64,
    pub llm_profile: Option<String>,
    pub zone1_chars: i64,
    pub zone2_chars: i64,
    pub zone3_chars: i64,
    pub zone4_chars: i64,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub output_tokens: i64,
    pub cache_hit_pct: f64,
    pub lore_hits: Vec<String>,
    pub jargon_hits: Vec<String>,
    pub fact_hits: Vec<String>,
    pub tools: Vec<String>,
}

impl ScopedMemoryStore {
    pub fn load_room_tempo(
        &self,
        scope: &ActiveScope,
        now_ts: i64,
    ) -> Result<TempoState, MemoryError> {
        self.load_room_tempo_as_of(scope, now_ts, None)
    }

    pub fn load_room_tempo_as_of(
        &self,
        scope: &ActiveScope,
        now_ts: i64,
        as_of_seq: Option<i64>,
    ) -> Result<TempoState, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let row = conn
            .query_row(
                "SELECT tag, level, updated_ts, updated_seq FROM room_tempo WHERE scope = ?1",
                params![scope.to_key()],
                |r| {
                    Ok(TempoState {
                        tag: RoomTempoTag::from_db(&r.get::<_, String>(0)?),
                        level: AffectLevel::clamped(r.get::<_, i64>(1)?),
                        updated_ts: r.get(2)?,
                        updated_seq: r.get(3)?,
                    })
                },
            )
            .optional()?;
        Ok(row
            .filter(|st| as_of_seq.is_none_or(|cap| st.updated_seq <= cap))
            .unwrap_or_else(|| TempoState::neutral(now_ts, 0)))
    }

    pub fn save_room_tempo(
        &self,
        scope: &ActiveScope,
        state: &TempoState,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO room_tempo (scope, tag, level, updated_ts, updated_seq)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(scope) DO UPDATE SET tag=excluded.tag, level=excluded.level, updated_ts=excluded.updated_ts, updated_seq=excluded.updated_seq",
            params![
                scope.to_key(),
                state.tag.as_str(),
                state.level.value() as i64,
                state.updated_ts,
                state.updated_seq,
            ],
        )?;
        Ok(())
    }

    pub fn load_actor_stance(
        &self,
        scope: &ActiveScope,
        actor_id: &str,
    ) -> Result<Option<ActorStance>, MemoryError> {
        self.load_actor_stance_as_of(scope, actor_id, None)
    }

    pub fn load_actor_stance_as_of(
        &self,
        scope: &ActiveScope,
        actor_id: &str,
        as_of_seq: Option<i64>,
    ) -> Result<Option<ActorStance>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let row = conn
            .query_row(
                "SELECT tag, level, reason, snippet, event_id, updated_ts, updated_seq
                 FROM actor_stance WHERE scope = ?1 AND actor_id = ?2",
                params![scope.to_key(), actor_id],
                |r| {
                    Ok(ActorStance {
                        tag: ActorStanceTag::from_db(&r.get::<_, String>(0)?),
                        level: AffectLevel::clamped(r.get::<_, i64>(1)?),
                        reason: StanceReason::from_db(&r.get::<_, String>(2)?),
                        snippet: r.get(3)?,
                        event_id: r.get(4)?,
                        updated_ts: r.get(5)?,
                        updated_seq: r.get(6)?,
                    })
                },
            )
            .optional()?;
        Ok(row.filter(|st| as_of_seq.is_none_or(|cap| st.updated_seq <= cap)))
    }

    pub fn save_actor_stance(
        &self,
        scope: &ActiveScope,
        actor_id: &str,
        stance: &ActorStance,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO actor_stance (scope, actor_id, tag, level, reason, snippet, event_id, updated_ts, updated_seq)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(scope, actor_id) DO UPDATE SET
               tag=excluded.tag, level=excluded.level, reason=excluded.reason,
               snippet=excluded.snippet, event_id=excluded.event_id,
               updated_ts=excluded.updated_ts, updated_seq=excluded.updated_seq",
            params![
                scope.to_key(),
                actor_id,
                stance.tag.as_str(),
                stance.level.value() as i64,
                stance.reason.as_str(),
                stance.snippet,
                stance.event_id,
                stance.updated_ts,
                stance.updated_seq,
            ],
        )?;
        Ok(())
    }

    /// Appends one Stage 1 gate decision to the measurement log.
    pub fn record_gate_decision(&self, rec: &GateDecisionRecord) -> Result<i64, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO gate_decisions (ts, scope, frame_id, primary_event_id, event_ids_json, provider, model_action, final_action, model_prob, entropy, raw_probs_json, gate_bias, mentions_bot, degraded, latency_ms, shadow, posture)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
            params![
                rec.ts,
                rec.scope_key,
                rec.frame_id,
                rec.primary_event_id,
                serde_json::to_string(&rec.event_ids).unwrap_or_else(|_| "[]".to_string()),
                rec.provider,
                rec.model_action,
                rec.final_action,
                rec.model_prob,
                rec.entropy,
                serde_json::to_string(&rec.raw_probs).unwrap_or_else(|_| "{}".to_string()),
                rec.gate_bias,
                rec.mentions_bot,
                rec.degraded,
                rec.latency_ms as i64,
                rec.shadow,
                rec.posture,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// Every logged gate decision, oldest first, without message text (includes pre-calibration
    /// `raw_probs`, `entropy`, and `gate_bias` for `gate-fit` calibration fitting).
    pub fn list_gate_decisions(&self) -> Result<Vec<GateDecisionRow>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        list_gate_decisions_conn(&conn)
    }

    /// Draws a random unlabelled sample for a human to judge: up to `per_stratum` decisions where
    /// the bot would have responded and up to `per_stratum` where it stayed silent. Responding is
    /// rare, so sampling the two strata separately is what makes precision measurable at all.
    /// Message text is read from `events` now, so recalled messages are simply absent.
    pub fn sample_unlabeled_gate_decisions(
        &self,
        per_stratum: usize,
    ) -> Result<Vec<GateDecisionSample>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        sample_unlabeled_gate_decisions_conn(&conn, per_stratum)
    }

    /// Stores a human judgement (`"respond"` or `"silent"`); returns whether the decision exists.
    pub fn label_gate_decision(
        &self,
        decision_id: i64,
        label: &str,
        now_ts: i64,
    ) -> Result<bool, MemoryError> {
        if !matches!(label, "respond" | "silent") {
            return Err(MemoryError::PolicyViolation(format!(
                "gate label must be `respond` or `silent`, got `{label}`"
            )));
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let changed = conn.execute(
            "UPDATE gate_decisions SET label = ?1, labeled_at = ?2 WHERE decision_id = ?3",
            params![label, now_ts, decision_id],
        )?;
        Ok(changed > 0)
    }

    /// Whether every `ev:<seq>` cited by `line` is an unrecalled, direct (non-forwarded) message in
    /// `scope` written by `actor_id` — the condition for a people-card `[fact]` about that actor.
    pub fn line_cites_only_actor(
        &self,
        scope: &ActiveScope,
        actor_id: &str,
        line: &str,
    ) -> Result<bool, MemoryError> {
        let refs = extract_ev_refs(line);
        if refs.is_empty() {
            return Ok(false);
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        for seq in refs {
            let row: Option<(String, String)> = conn
                .query_row(
                    "SELECT actor_id, payload_json FROM events WHERE seq = ?1 AND scope = ?2 AND event_type = 'message' AND recalled_at IS NULL",
                    params![seq, scope.to_key()],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            match row {
                Some((author, payload_json))
                    if author == actor_id && !is_forwarded_payload(&payload_json) => {}
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    /// Whether every `ev:<seq>` cited by `line` is an unrecalled, direct (non-forwarded) message in
    /// `scope` from `trust_tier >= MEMBER` — the universal requirement for `[fact]` in ANY memory file.
    pub fn line_cites_only_direct_trusted_messages(
        &self,
        scope: &ActiveScope,
        line: &str,
    ) -> Result<bool, MemoryError> {
        let refs = extract_ev_refs(line);
        if refs.is_empty() {
            return Ok(false);
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        for seq in refs {
            let row: Option<(String, String)> = conn
                .query_row(
                    "SELECT trust_tier, payload_json FROM events WHERE seq = ?1 AND scope = ?2 AND event_type = 'message' AND recalled_at IS NULL",
                    params![seq, scope.to_key()],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            match row {
                Some((tier, payload_json))
                    if matches!(tier.as_str(), "OWNER" | "TRUSTED" | "MEMBER")
                        && !is_forwarded_payload(&payload_json) => {}
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    /// Mirrors one `SingleActorLoopGuard` entry into SQLite; `None` (streak cleared) deletes the row.
    pub fn save_loop_guard_entry(
        &self,
        scope_key: &str,
        entry: Option<(&str, u32, i64)>,
        now_ts: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        match entry {
            Some((actor_id, streak, cooldown_until)) if streak > 0 => {
                conn.execute(
                    "INSERT INTO loop_guard_state (scope, last_actor_id, streak, cooldown_until, updated_ts)
                     VALUES (?1, ?2, ?3, ?4, ?5)
                     ON CONFLICT(scope) DO UPDATE SET
                       last_actor_id = excluded.last_actor_id,
                       streak = excluded.streak,
                       cooldown_until = excluded.cooldown_until,
                       updated_ts = excluded.updated_ts",
                    params![scope_key, actor_id, streak, cooldown_until, now_ts],
                )?;
            }
            _ => {
                conn.execute(
                    "DELETE FROM loop_guard_state WHERE scope = ?1",
                    params![scope_key],
                )?;
            }
        }
        Ok(())
    }

    /// Loads the most recently touched loop-guard rows as `(scope_key, actor_id, streak, cooldown_until)`.
    pub fn load_loop_guard_entries(
        &self,
        limit: usize,
    ) -> Result<Vec<(String, String, u32, i64)>, MemoryError> {
        Ok(self
            .load_loop_guard_entries_with_ts(limit)?
            .into_iter()
            .map(|(scope, actor, streak, until, _)| (scope, actor, streak, until))
            .collect())
    }

    /// Loads the most recently touched loop-guard rows including `updated_ts` (last reply timestamp).
    pub fn load_loop_guard_entries_with_ts(
        &self,
        limit: usize,
    ) -> Result<Vec<LoopGuardRow>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT scope, last_actor_id, streak, cooldown_until, updated_ts FROM loop_guard_state
             ORDER BY updated_ts DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Mirrors one scope's persona drift counter and pending corrective rule into SQLite.
    pub fn save_persona_drift_state(
        &self,
        scope_key: &str,
        reply_turns: u32,
        pending_corrective: Option<&str>,
        now_ts: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO persona_drift_state (scope, reply_turns, pending_corrective, updated_ts)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(scope) DO UPDATE SET
               reply_turns = excluded.reply_turns,
               pending_corrective = excluded.pending_corrective,
               updated_ts = excluded.updated_ts",
            params![scope_key, reply_turns, pending_corrective, now_ts],
        )?;
        Ok(())
    }

    /// Loads the most recently touched drift rows as `(scope_key, reply_turns, pending_corrective, updated_ts)`.
    pub fn load_persona_drift_states(
        &self,
        limit: usize,
    ) -> Result<Vec<PersonaDriftRow>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT scope, reply_turns, pending_corrective, updated_ts FROM persona_drift_state
             ORDER BY updated_ts DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Lists slow-brain task starts (reminders excluded) since `since_ts` in chronological order
    /// as `(scope_key, requester_id, created_at)` so the slow budget survives a restart.
    pub fn list_slow_task_starts_since(
        &self,
        since_ts: i64,
    ) -> Result<Vec<(String, String, i64)>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT scope, requester_id, created_at FROM worker_tasks
             WHERE run_at IS NULL AND created_at >= ?1
             ORDER BY created_at ASC",
        )?;
        let rows = stmt
            .query_map(params![since_ts], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn count_recent_bot_replies(
        &self,
        scope: &ActiveScope,
        since_ts: i64,
    ) -> Result<u32, MemoryError> {
        self.count_recent_bot_replies_as_of(scope, since_ts, None)
    }

    pub fn count_recent_bot_replies_as_of(
        &self,
        scope: &ActiveScope,
        since_ts: i64,
        as_of_seq: Option<i64>,
    ) -> Result<u32, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let cnt: i64 = conn.query_row(
            "SELECT COUNT(*) FROM events
             WHERE scope = ?1 AND event_type = 'bot_reply' AND ts >= ?2
               AND (?3 IS NULL OR seq <= ?3)",
            params![scope.to_key(), since_ts, as_of_seq],
            |r| r.get(0),
        )?;
        Ok(cnt.max(0) as u32)
    }

    // ========================================================================
    // Controlled Low-Frequency Proactive Engagement Helpers (V2)
    // ========================================================================

    /// Returns `(last_proactive_ts, consecutive_unanswered)` for `scope_key`.
    pub fn load_proactive_state(&self, scope_key: &str) -> Result<(i64, u32), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        Ok(conn
            .query_row(
                "SELECT last_proactive_ts, consecutive_unanswered
                 FROM proactive_state WHERE scope = ?1",
                params![scope_key],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?.max(0) as u32)),
            )
            .optional()?
            .unwrap_or((0, 0)))
    }

    pub fn record_proactive_sent(&self, scope_key: &str, now_ts: i64) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO proactive_state (scope, last_proactive_ts, consecutive_unanswered, updated_ts)
             VALUES (?1, ?2, 1, ?2)
             ON CONFLICT(scope) DO UPDATE SET
               last_proactive_ts = excluded.last_proactive_ts,
               consecutive_unanswered = consecutive_unanswered + 1,
               updated_ts = excluded.updated_ts",
            params![scope_key, now_ts],
        )?;
        Ok(())
    }

    pub fn reset_proactive_unanswered(
        &self,
        scope_key: &str,
        now_ts: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "UPDATE proactive_state
             SET consecutive_unanswered = 0, updated_ts = ?2
             WHERE scope = ?1 AND consecutive_unanswered > 0",
            params![scope_key, now_ts],
        )?;
        Ok(())
    }

    /// Lists scopes whose latest conversation turn was NOT sent by the bot, whose idle age falls
    /// within `[min_idle_ts, max_idle_ts]` (`max_idle_ts <= last_ts <= min_idle_ts`), and whose
    /// `consecutive_unanswered == 0`.
    pub fn list_proactive_candidate_scopes(
        &self,
        platform: &str,
        max_idle_ts: i64,
        min_idle_ts: i64,
        cooldown_cutoff_ts: i64,
        limit: usize,
    ) -> Result<Vec<(ActiveScope, String, i64)>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT e.scope, e.channel_id, e.ts
             FROM events e
             INNER JOIN (
               SELECT scope, MAX(seq) AS max_seq
               FROM events
               WHERE platform = ?1
                 AND scope != 'self'
                 AND recalled_at IS NULL
                 AND event_type IN ('message', 'bot_reply', 'bot_followup')
               GROUP BY scope
             ) latest ON latest.scope = e.scope AND latest.max_seq = e.seq
             LEFT JOIN proactive_state ps ON ps.scope = e.scope
             WHERE e.event_type = 'message'
               AND e.ts >= ?2
               AND e.ts <= ?3
               AND COALESCE(ps.consecutive_unanswered, 0) = 0
               AND COALESCE(ps.last_proactive_ts, 0) <= ?4
             ORDER BY e.ts DESC
             LIMIT ?5",
        )?;
        let raw: Vec<(String, String, i64)> = stmt
            .query_map(
                params![
                    platform,
                    max_idle_ts,
                    min_idle_ts,
                    cooldown_cutoff_ts,
                    limit as i64
                ],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )?
            .collect::<Result<Vec<_>, _>>()?;
        let mut out = Vec::new();
        for (sc, ch, ts) in raw {
            if let Ok(active) = ActiveScope::try_from(sc) {
                out.push((active, ch, ts));
            }
        }
        Ok(out)
    }

    // ========================================================================
    // Offline Dreaming Helpers (Neighborhood Sampling, Cursors, Raw+SHA, Audit)
    // ========================================================================

    /// Lists scopes with undreamed high-salience (`>= 0.5`) events OR an accumulated backlog of
    /// `>= 12` unflagged (`< 0.5`) messages for low-rate unflagged window sampling (RFC-0001 §9 #2).
    pub fn list_scopes_with_undreamed_events(&self) -> Result<Vec<ActiveScope>, MemoryError> {
        const UNFLAGGED_BACKLOG_MIN: i64 = 12;
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT e.scope
             FROM events e
             LEFT JOIN dream_cursors d ON d.scope = e.scope
             WHERE e.scope != 'self'
               AND e.event_type = 'message'
               AND e.recalled_at IS NULL
               AND e.seq > COALESCE(d.last_dreamed_seq, 0)
             GROUP BY e.scope
             HAVING SUM(CASE WHEN e.salience >= 0.5 THEN 1 ELSE 0 END) > 0
                 OR COUNT(*) >= ?1",
        )?;
        let raw_scopes: Vec<String> = stmt
            .query_map(params![UNFLAGGED_BACKLOG_MIN], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        let mut out = Vec::new();
        for s in raw_scopes {
            if let Ok(active) = ActiveScope::try_from(s) {
                out.push(active);
            }
        }
        Ok(out)
    }

    pub fn get_dream_cursor(&self, scope: &ActiveScope) -> Result<i64, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        Ok(conn
            .query_row(
                "SELECT last_dreamed_seq FROM dream_cursors WHERE scope = ?1",
                params![scope.to_key()],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0))
    }

    /// Returns `(last_dreamed_seq, consecutive_rejections, last_rejected_watermark)` for `scope`.
    pub fn get_dream_cursor_state(
        &self,
        scope: &ActiveScope,
    ) -> Result<(i64, u32, i64), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        Ok(conn
            .query_row(
                "SELECT last_dreamed_seq, consecutive_rejections, last_rejected_watermark
                 FROM dream_cursors WHERE scope = ?1",
                params![scope.to_key()],
                |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, i64>(1)?.max(0) as u32,
                        r.get::<_, i64>(2)?,
                    ))
                },
            )
            .optional()?
            .unwrap_or((0, 0, 0)))
    }

    /// Records a guardrail rejection on `watermark_seq` and returns the updated consecutive count.
    pub fn record_dream_rejection(
        &self,
        scope: &ActiveScope,
        watermark_seq: i64,
        now_ts: i64,
    ) -> Result<u32, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let prev: Option<(i64, i64)> = conn
            .query_row(
                "SELECT consecutive_rejections, last_rejected_watermark
                 FROM dream_cursors WHERE scope = ?1",
                params![scope.to_key()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let next_count = match prev {
            Some((cnt, prev_wm)) if prev_wm == watermark_seq => cnt.saturating_add(1),
            _ => 1,
        };
        conn.execute(
            "INSERT INTO dream_cursors (scope, last_dreamed_seq, consecutive_rejections, last_rejected_watermark, updated_at)
             VALUES (?1, 0, ?2, ?3, ?4)
             ON CONFLICT(scope) DO UPDATE SET
               consecutive_rejections = excluded.consecutive_rejections,
               last_rejected_watermark = excluded.last_rejected_watermark,
               updated_at = excluded.updated_at",
            params![scope.to_key(), next_count, watermark_seq, now_ts],
        )?;
        Ok(next_count.max(0) as u32)
    }

    pub fn advance_dream_cursor(
        &self,
        scope: &ActiveScope,
        last_seq: i64,
        now_ts: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO dream_cursors (scope, last_dreamed_seq, consecutive_rejections, last_rejected_watermark, updated_at)
             VALUES (?1, ?2, 0, 0, ?3)
             ON CONFLICT(scope) DO UPDATE SET
               last_dreamed_seq = MAX(last_dreamed_seq, excluded.last_dreamed_seq),
               consecutive_rejections = 0,
               last_rejected_watermark = 0,
               updated_at = excluded.updated_at",
            params![scope.to_key(), last_seq, now_ts],
        )?;
        Ok(())
    }

    /// Lists scopes with any unrecalled chat or bot events newer than their independent
    /// continuity cursors (`last_self_claims_seq` / `last_plans_seq`), regardless of salience or
    /// message count, so quiet chats never miss follow-ups or self-memory extraction.
    pub fn list_scopes_with_unscanned_continuity_events(
        &self,
    ) -> Result<Vec<ActiveScope>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT DISTINCT e.scope
             FROM events e
             LEFT JOIN dream_cursors d ON d.scope = e.scope
             WHERE e.scope != 'self'
               AND e.recalled_at IS NULL
               AND (
                 (e.event_type = 'message' AND e.seq > COALESCE(d.last_plans_seq, 0))
                 OR (e.event_type IN ('bot_reply', 'bot_followup')
                     AND e.seq > COALESCE(d.last_self_claims_seq, 0))
               )",
        )?;
        let raw_scopes: Vec<String> = stmt
            .query_map([], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(raw_scopes
            .into_iter()
            .filter_map(|s| ActiveScope::try_from(s).ok())
            .collect())
    }

    /// Returns `(last_self_claims_seq, last_plans_seq)` for `scope`.
    pub fn get_continuity_cursors(&self, scope: &ActiveScope) -> Result<(i64, i64), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        Ok(conn
            .query_row(
                "SELECT last_self_claims_seq, last_plans_seq
                 FROM dream_cursors WHERE scope = ?1",
                params![scope.to_key()],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)),
            )
            .optional()?
            .unwrap_or((0, 0)))
    }

    pub fn advance_self_claims_cursor(
        &self,
        scope: &ActiveScope,
        last_seq: i64,
        now_ts: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO dream_cursors (scope, last_dreamed_seq, consecutive_rejections, last_rejected_watermark, last_self_claims_seq, last_plans_seq, updated_at)
             VALUES (?1, 0, 0, 0, ?2, 0, ?3)
             ON CONFLICT(scope) DO UPDATE SET
               last_self_claims_seq = MAX(last_self_claims_seq, excluded.last_self_claims_seq),
               updated_at = excluded.updated_at",
            params![scope.to_key(), last_seq, now_ts],
        )?;
        Ok(())
    }

    pub fn advance_plans_cursor(
        &self,
        scope: &ActiveScope,
        last_seq: i64,
        now_ts: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO dream_cursors (scope, last_dreamed_seq, consecutive_rejections, last_rejected_watermark, last_self_claims_seq, last_plans_seq, updated_at)
             VALUES (?1, 0, 0, 0, 0, ?2, ?3)
             ON CONFLICT(scope) DO UPDATE SET
               last_plans_seq = MAX(last_plans_seq, excluded.last_plans_seq),
               updated_at = excluded.updated_at",
            params![scope.to_key(), last_seq, now_ts],
        )?;
        Ok(())
    }

    /// Samples high-salience (`>= 0.5`) anchor events CHRONOLOGICALLY (`ORDER BY seq ASC LIMIT max_anchors`)
    /// after `after_seq`, PLUS low-rate deterministic unflagged (`salience < 0.5`) windows (RFC-0001 §9 #2:
    /// up to 2 unflagged anchors per page when unflagged backlog >= 12 or striding every 20 unflagged messages)
    /// so a missed/degraded online salience call can never permanently hide important conversation!
    /// Fetches bounded `[anchor-3, anchor+5]` same-scope neighborhoods via indexed queries.
    /// Returns `(ordered_events, cursor_watermark_seq)` so cursor advancement NEVER skips un-sampled anchors.
    pub fn sample_dreaming_neighborhoods(
        &self,
        scope: &ActiveScope,
        after_seq: i64,
        max_anchors: usize,
    ) -> Result<(Vec<SampledDreamEvent>, i64), MemoryError> {
        const UNFLAGGED_BACKLOG_MIN: usize = 12;
        const UNFLAGGED_STRIDE: usize = 20;
        const MAX_UNFLAGGED_ANCHORS: usize = 2;

        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let scope_key = scope.to_key();

        let mut anchor_stmt = conn.prepare(
            "SELECT seq FROM events
             WHERE scope = ?1 AND seq > ?2 AND event_type = 'message'
               AND recalled_at IS NULL AND salience >= 0.5
             ORDER BY seq ASC LIMIT ?3",
        )?;
        let mut anchors: Vec<i64> = anchor_stmt
            .query_map(params![scope_key, after_seq, max_anchors as i64], |r| {
                r.get(0)
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut cursor_watermark = *anchors.last().unwrap_or(&after_seq);

        // Low-rate unflagged window sampling:
        // - If high-salience anchors filled the page (`anchors.len() == max_anchors`), only sample
        //   unflagged messages BEFORE `cursor_watermark` so we never leapfrog un-sampled high-salience rows.
        // - Otherwise scan up to 64 unflagged messages after `after_seq` and pick <= 2 deterministic anchors.
        let unflagged_seqs: Vec<i64> =
            if anchors.len() >= max_anchors && cursor_watermark > after_seq {
                let mut u_stmt = conn.prepare(
                    "SELECT seq FROM events
                 WHERE scope = ?1 AND seq > ?2 AND seq < ?3
                   AND event_type = 'message' AND recalled_at IS NULL AND salience < 0.5
                 ORDER BY seq ASC LIMIT 64",
                )?;
                u_stmt
                    .query_map(params![scope_key, after_seq, cursor_watermark], |r| {
                        r.get(0)
                    })?
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                let mut u_stmt = conn.prepare(
                    "SELECT seq FROM events
                 WHERE scope = ?1 AND seq > ?2
                   AND event_type = 'message' AND recalled_at IS NULL AND salience < 0.5
                 ORDER BY seq ASC LIMIT 64",
                )?;
                u_stmt
                    .query_map(params![scope_key, after_seq], |r| r.get(0))?
                    .collect::<Result<Vec<_>, _>>()?
            };

        if unflagged_seqs.len() >= UNFLAGGED_BACKLOG_MIN {
            let mut added_unflagged = 0usize;
            for (idx, &seq) in unflagged_seqs.iter().enumerate() {
                if ((idx + 1) % UNFLAGGED_STRIDE == 0
                    || (unflagged_seqs.len() < UNFLAGGED_STRIDE && idx == unflagged_seqs.len() / 2))
                    && !anchors.contains(&seq)
                {
                    anchors.push(seq);
                    added_unflagged += 1;
                    if added_unflagged >= MAX_UNFLAGGED_ANCHORS {
                        break;
                    }
                }
            }
            // If there were NO high-salience anchors, advance watermark to the tail of the scanned
            // unflagged batch so we don't re-sample the exact same quiet window on every Dream run.
            if cursor_watermark == after_seq
                && let Some(&last_scanned) = unflagged_seqs.last()
            {
                cursor_watermark = last_scanned;
            }
        }

        if anchors.is_empty() {
            return Ok((Vec::new(), after_seq));
        }
        anchors.sort_unstable();
        anchors.dedup();
        cursor_watermark = cursor_watermark.max(*anchors.last().unwrap_or(&after_seq));

        let mut prev_stmt = conn.prepare(
            "SELECT e.seq, e.actor_id, COALESCE(e.actor_name, e.actor_id), e.trust_tier, e.salience, e.text_content, e.payload_json, e.reply_to_id,
                    CASE WHEN e.reply_to_id IS NOT NULL AND (
                        EXISTS(SELECT 1 FROM events r WHERE r.scope = e.scope AND r.event_id = e.reply_to_id AND r.recalled_at IS NOT NULL)
                        OR EXISTS(SELECT 1 FROM recall_tombstones rt WHERE rt.scope = e.scope AND rt.event_id = e.reply_to_id)
                    ) THEN 1 ELSE 0 END, e.ts
             FROM events e
             WHERE e.scope = ?1 AND e.seq <= ?2 AND e.event_type = 'message'
               AND e.recalled_at IS NULL
               AND (e.text_content IS NOT NULL OR (e.payload_json != '{}' AND e.payload_json != ''))
             ORDER BY e.seq DESC LIMIT 4",
        )?;
        let mut next_stmt = conn.prepare(
            "SELECT e.seq, e.actor_id, COALESCE(e.actor_name, e.actor_id), e.trust_tier, e.salience, e.text_content, e.payload_json, e.reply_to_id,
                    CASE WHEN e.reply_to_id IS NOT NULL AND (
                        EXISTS(SELECT 1 FROM events r WHERE r.scope = e.scope AND r.event_id = e.reply_to_id AND r.recalled_at IS NOT NULL)
                        OR EXISTS(SELECT 1 FROM recall_tombstones rt WHERE rt.scope = e.scope AND rt.event_id = e.reply_to_id)
                    ) THEN 1 ELSE 0 END, e.ts
             FROM events e
             WHERE e.scope = ?1 AND e.seq > ?2 AND e.event_type = 'message'
               AND e.recalled_at IS NULL
               AND (e.text_content IS NOT NULL OR (e.payload_json != '{}' AND e.payload_json != ''))
             ORDER BY e.seq ASC LIMIT 5",
        )?;

        let row_to_dream_ev =
            |r: &rusqlite::Row<'_>| -> Result<Option<SampledDreamEvent>, rusqlite::Error> {
                let seq: i64 = r.get(0)?;
                let actor_id: String = r.get(1)?;
                let actor_name: String = r.get(2)?;
                let trust_tier: String = r.get(3)?;
                let salience: f64 = r.get(4)?;
                let text_content: Option<String> = r.get(5)?;
                let payload_json: String = r.get(6)?;
                let reply_to_id: Option<String> = r.get(7)?;
                let reply_recalled: i64 = r.get(8)?;
                let ts: i64 = r.get(9)?;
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
                    text_content
                } else {
                    render_event_plain_summary(
                        text_content.as_deref(),
                        &atts,
                        rc.as_ref(),
                        fc.as_ref(),
                    )
                };
                Ok(rendered.map(|text| SampledDreamEvent {
                    seq,
                    actor_id,
                    actor_name,
                    trust_tier,
                    salience,
                    ts,
                    text,
                }))
            };

        let mut dedup: std::collections::BTreeMap<i64, SampledDreamEvent> =
            std::collections::BTreeMap::new();
        for anchor_seq in &anchors {
            let prev_rows = prev_stmt
                .query_map(params![scope_key, anchor_seq], row_to_dream_ev)?
                .collect::<Result<Vec<_>, _>>()?;
            for ev in prev_rows.into_iter().flatten() {
                dedup.insert(ev.seq, ev);
            }
            let next_rows = next_stmt
                .query_map(params![scope_key, anchor_seq], row_to_dream_ev)?
                .collect::<Result<Vec<_>, _>>()?;
            for ev in next_rows.into_iter().flatten() {
                dedup.insert(ev.seq, ev);
            }
        }
        Ok((dedup.into_values().collect(), cursor_watermark))
    }

    pub fn read_disk_wiki_with_sha(
        &self,
        scope: &MemoryScope,
        filename: WikiFilename,
    ) -> Result<(String, Option<String>), MemoryError> {
        let path = self.scope_dir(scope).join(filename.as_str());
        if path.exists() {
            let content = fs::read_to_string(path)?;
            let sha = sha256_hex(&content);
            Ok((content, Some(sha)))
        } else {
            Ok((String::new(), None))
        }
    }

    /// Returns the timestamp of the actor's most recent non-recalled message in `scope`
    /// (checks ALL messages, not just `salience >= 0.5`, so active daily chatter is never mis-archived!).
    pub fn last_actor_activity_ts(
        &self,
        scope: &ActiveScope,
        actor_id: &str,
    ) -> Result<Option<i64>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let ts: Option<i64> = conn
            .query_row(
                "SELECT MAX(ts) FROM events WHERE scope = ?1 AND actor_id = ?2 AND event_type = 'message' AND recalled_at IS NULL",
                params![scope.to_key(), actor_id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        Ok(ts)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_dream_run(
        &self,
        run_id: &str,
        started_at: i64,
        finished_at: i64,
        from_seq: i64,
        to_seq: i64,
        scopes_json: &str,
        summary_json: &str,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO dream_runs (run_id, started_at, finished_at, from_event_seq, to_event_seq, scopes_touched, summary_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![run_id, started_at, finished_at, from_seq, to_seq, scopes_json, summary_json],
        )?;
        Ok(())
    }

    /// Lists all group scopes that have a `people.md` file on disk (ignoring `_template`),
    /// enabling zero-LLM 90-day inactive card archival sweeps even on quiet groups.
    pub fn list_group_scopes_with_people_wiki(&self) -> Result<Vec<ActiveScope>, MemoryError> {
        let mut out = Vec::new();
        let groups_dir = self.wiki_root.join("groups");
        if !groups_dir.is_dir() {
            return Ok(out);
        }
        for plat_entry in fs::read_dir(&groups_dir)?.flatten() {
            let plat_path = plat_entry.path();
            if !plat_path.is_dir() {
                continue;
            }
            let Some(platform) = plat_path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if platform.starts_with('_') {
                continue;
            }
            for id_entry in fs::read_dir(&plat_path)?.flatten() {
                let id_path = id_entry.path();
                if !id_path.is_dir() || !id_path.join("people.md").exists() {
                    continue;
                }
                let Some(gid) = id_path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if gid.starts_with('_') {
                    continue;
                }
                if let Ok(scope) = ActiveScope::group(platform, gid) {
                    out.push(scope);
                }
            }
        }
        Ok(out)
    }

    // ========================================================================
    // Slow-Brain Worker Tasks & Intraday Scheduled Reminders
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    pub fn insert_worker_task(
        &self,
        task_id: &str,
        scope: &ActiveScope,
        channel_id: &str,
        trigger_event_id: &str,
        requester_id: &str,
        effective_tier: crate::core::types::TrustTier,
        goal: &str,
        skills_loaded_json: &str,
        status: &str,
        run_at: Option<i64>,
        created_at: i64,
    ) -> Result<(), MemoryError> {
        let sources = vec![trigger_event_id.to_string()];
        self.insert_worker_task_with_sources(
            task_id,
            scope,
            channel_id,
            trigger_event_id,
            &sources,
            requester_id,
            effective_tier,
            goal,
            skills_loaded_json,
            status,
            run_at,
            created_at,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_worker_task_with_sources(
        &self,
        task_id: &str,
        scope: &ActiveScope,
        channel_id: &str,
        trigger_event_id: &str,
        source_event_ids: &[String],
        requester_id: &str,
        effective_tier: crate::core::types::TrustTier,
        goal: &str,
        skills_loaded_json: &str,
        status: &str,
        run_at: Option<i64>,
        created_at: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut all_sources: Vec<String> = source_event_ids.to_vec();
        if !all_sources.iter().any(|s| s == trigger_event_id) {
            all_sources.push(trigger_event_id.to_string());
        }
        for eid in &all_sources {
            let is_recalled: Option<Option<i64>> = conn
                .query_row(
                    "SELECT recalled_at FROM events WHERE scope = ?1 AND event_id = ?2",
                    params![scope.to_key(), eid],
                    |r| r.get(0),
                )
                .optional()?;
            if is_recalled.flatten().is_some() {
                return Err(MemoryError::PolicyViolation(
                    "trigger event was recalled".to_string(),
                ));
            }
        }
        let sources_json = serde_json::to_string(&all_sources).unwrap_or_else(|_| "[]".to_string());
        conn.execute(
            "INSERT INTO worker_tasks (task_id, scope, channel_id, trigger_event_id, source_event_ids_json, requester_id, effective_tier, goal, skills_loaded, status, run_at, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                task_id,
                scope.to_key(),
                channel_id,
                trigger_event_id,
                sources_json,
                requester_id,
                effective_tier.as_str(),
                goal,
                skills_loaded_json,
                status,
                run_at,
                created_at,
            ],
        )?;
        Ok(())
    }

    /// Atomically checks per-scope AND per-actor reminder caps inside a single SQLite transaction
    /// before inserting a `'SCHEDULED'` reminder (eliminates TOCTOU quota-race DoS).
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_reminder_atomic(
        &self,
        task_id: &str,
        scope: &ActiveScope,
        channel_id: &str,
        trigger_event_id: &str,
        requester_id: &str,
        effective_tier: crate::core::types::TrustTier,
        goal: &str,
        run_at: i64,
        created_at: i64,
        max_per_scope: usize,
        max_per_actor: usize,
    ) -> Result<(), MemoryError> {
        self.schedule_reminder_atomic_with_sources(
            task_id,
            scope,
            channel_id,
            trigger_event_id,
            &[trigger_event_id.to_string()],
            requester_id,
            effective_tier,
            goal,
            run_at,
            created_at,
            max_per_scope,
            max_per_actor,
        )
    }

    /// Multi-burst variant of `schedule_reminder_atomic` that verifies EVERY contributing burst
    /// `source_event_ids` against both `events.recalled_at` and `recall_tombstones`, and persists
    /// `source_event_ids_json` so recalling ANY burst message cancels and redacts the reminder.
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_reminder_atomic_with_sources(
        &self,
        task_id: &str,
        scope: &ActiveScope,
        channel_id: &str,
        trigger_event_id: &str,
        source_event_ids: &[String],
        requester_id: &str,
        effective_tier: crate::core::types::TrustTier,
        goal: &str,
        run_at: i64,
        created_at: i64,
        max_per_scope: usize,
        max_per_actor: usize,
    ) -> Result<(), MemoryError> {
        let short_id = crate::skills::cron::derive_reminder_short_id(task_id);
        self.schedule_reminder_v3_atomic(&ReminderScheduleSpec {
            task_id: task_id.to_string(),
            short_id,
            scope: scope.clone(),
            channel_id: channel_id.to_string(),
            trigger_event_id: trigger_event_id.to_string(),
            source_event_ids: source_event_ids.to_vec(),
            requester_id: requester_id.to_string(),
            effective_tier,
            goal: goal.to_string(),
            schedule_kind: "once".to_string(),
            cron_expr: None,
            tz_spec: "UTC+00:00".to_string(),
            run_at,
            max_fires: 1,
            expires_at: None,
            mention_targets: Vec::new(),
            created_at,
            max_per_scope,
            max_per_actor,
            max_cron_per_scope: usize::MAX,
            max_cron_per_actor: usize::MAX,
        })
    }

    /// RFC-0004 Pillar 1 atomic reminder scheduler supporting both one-shot (`once`) and recurring
    /// (`cron`) reminders with burst recall checks, per-scope/actor total & cron caps, and structured mentions.
    pub fn schedule_reminder_v3_atomic(
        &self,
        spec: &ReminderScheduleSpec,
    ) -> Result<(), MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let scope_key = spec.scope.to_key();
        let mut all_sources: Vec<String> = spec.source_event_ids.clone();
        if !all_sources.iter().any(|s| s == &spec.trigger_event_id) {
            all_sources.push(spec.trigger_event_id.clone());
        }
        verify_sources_not_recalled_in_tx(&tx, &scope_key, &all_sources)?;

        let scope_cnt: i64 = tx.query_row(
            "SELECT COUNT(*) FROM worker_tasks WHERE scope = ?1 AND status = 'SCHEDULED'",
            params![scope_key],
            |r| r.get(0),
        )?;
        if scope_cnt.max(0) as usize >= spec.max_per_scope {
            return Err(MemoryError::PolicyViolation(
                "per-scope scheduled reminder cap reached".to_string(),
            ));
        }
        let actor_cnt: i64 = tx.query_row(
            "SELECT COUNT(*) FROM worker_tasks WHERE scope = ?1 AND requester_id = ?2 AND status = 'SCHEDULED'",
            params![scope_key, spec.requester_id],
            |r| r.get(0),
        )?;
        if actor_cnt.max(0) as usize >= spec.max_per_actor {
            return Err(MemoryError::PolicyViolation(
                "per-actor scheduled reminder cap reached".to_string(),
            ));
        }
        if spec.schedule_kind == "cron" {
            let cron_scope_cnt: i64 = tx.query_row(
                "SELECT COUNT(*) FROM worker_tasks
                 WHERE scope = ?1 AND status = 'SCHEDULED' AND schedule_kind = 'cron'",
                params![scope_key],
                |r| r.get(0),
            )?;
            if cron_scope_cnt.max(0) as usize >= spec.max_cron_per_scope {
                return Err(MemoryError::PolicyViolation(
                    "per-scope recurring cron reminder cap reached".to_string(),
                ));
            }
            let cron_actor_cnt: i64 = tx.query_row(
                "SELECT COUNT(*) FROM worker_tasks
                 WHERE scope = ?1 AND requester_id = ?2 AND status = 'SCHEDULED' AND schedule_kind = 'cron'",
                params![scope_key, spec.requester_id],
                |r| r.get(0),
            )?;
            if cron_actor_cnt.max(0) as usize >= spec.max_cron_per_actor {
                return Err(MemoryError::PolicyViolation(
                    "per-actor recurring cron reminder cap reached".to_string(),
                ));
            }
        }

        let sources_json = serde_json::to_string(&all_sources).unwrap_or_else(|_| "[]".to_string());
        let mentions_json =
            serde_json::to_string(&spec.mention_targets).unwrap_or_else(|_| "[]".to_string());
        tx.execute(
            "INSERT INTO worker_tasks (
                task_id, short_id, scope, channel_id, trigger_event_id, source_event_ids_json,
                requester_id, effective_tier, goal, skills_loaded, status, run_at,
                schedule_kind, cron_expr, tz_spec, mention_targets_json,
                fire_count, max_fires, expires_at, created_at
             ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6,
                ?7, ?8, ?9, '[\"schedule_reminder\"]', 'SCHEDULED', ?10,
                ?11, ?12, ?13, ?14,
                0, ?15, ?16, ?17
             )",
            params![
                spec.task_id,
                spec.short_id,
                scope_key,
                spec.channel_id,
                spec.trigger_event_id,
                sources_json,
                spec.requester_id,
                spec.effective_tier.as_str(),
                spec.goal,
                spec.run_at,
                spec.schedule_kind,
                spec.cron_expr,
                spec.tz_spec,
                mentions_json,
                i64::from(spec.max_fires.max(1)),
                spec.expires_at,
                spec.created_at,
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Lists active `SCHEDULED` reminders in `scope` (excluding recalled rows), ordered by `run_at ASC`.
    pub fn list_scheduled_reminders(
        &self,
        scope: &ActiveScope,
    ) -> Result<Vec<ScheduledReminderRow>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT task_id, short_id, requester_id, effective_tier, goal, schedule_kind,
                    cron_expr, tz_spec, COALESCE(run_at, 0), fire_count, max_fires, expires_at,
                    mention_targets_json
             FROM worker_tasks
             WHERE scope = ?1 AND status = 'SCHEDULED' AND goal != '[REDACTED_BY_RECALL]'
             ORDER BY run_at ASC LIMIT 100",
        )?;
        let rows = stmt
            .query_map(params![scope.to_key()], |r| {
                let task_id: String = r.get(0)?;
                let raw_short: String = r.get(1)?;
                let short_id = if raw_short.trim().is_empty() {
                    crate::skills::cron::derive_reminder_short_id(&task_id)
                } else {
                    raw_short
                };
                let tier_str: String = r.get(3)?;
                let mentions_raw: String = r.get(12)?;
                let mention_targets: Vec<MentionTarget> =
                    serde_json::from_str(&mentions_raw).unwrap_or_default();
                Ok(ScheduledReminderRow {
                    task_id,
                    short_id,
                    requester_id: r.get(2)?,
                    effective_tier: parse_trust_tier_db(&tier_str),
                    goal: r.get(4)?,
                    schedule_kind: r.get(5)?,
                    cron_expr: r.get(6)?,
                    tz_spec: r.get(7)?,
                    run_at: r.get(8)?,
                    fire_count: r.get::<_, i64>(9)?.max(0) as u32,
                    max_fires: r.get::<_, i64>(10)?.max(1) as u32,
                    expires_at: r.get(11)?,
                    mention_targets,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Lists active `SCHEDULED` reminders across ALL configured Owner `private/*` scopes when
    /// called from a verified Owner private DM (`MemoryScope::OwnerCanonical` cross-platform view).
    /// Every `group/*` scope and every non-Owner DM returns ONLY its own local `active_scope`!
    pub fn list_owner_canonical_reminders(
        &self,
        active_scope: &ActiveScope,
    ) -> Result<Vec<(String, ScheduledReminderRow)>, MemoryError> {
        if !self.firewall.is_verified_owner_private_scope(active_scope) {
            let local_key = active_scope.to_key();
            return Ok(self
                .list_scheduled_reminders(active_scope)?
                .into_iter()
                .map(|r| (local_key.clone(), r))
                .collect());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT scope, task_id, short_id, requester_id, effective_tier, goal, schedule_kind,
                    cron_expr, tz_spec, COALESCE(run_at, 0), fire_count, max_fires, expires_at,
                    mention_targets_json
             FROM worker_tasks
             WHERE scope LIKE 'private/%/%' AND status = 'SCHEDULED' AND goal != '[REDACTED_BY_RECALL]'
             ORDER BY run_at ASC LIMIT 100",
        )?;
        let mut out = Vec::new();
        let rows = stmt.query_map([], |r| {
            let scope_str: String = r.get(0)?;
            let task_id: String = r.get(1)?;
            let raw_short: String = r.get(2)?;
            let short_id = if raw_short.trim().is_empty() {
                crate::skills::cron::derive_reminder_short_id(&task_id)
            } else {
                raw_short
            };
            let tier_str: String = r.get(4)?;
            let mentions_raw: String = r.get(13)?;
            let mention_targets: Vec<MentionTarget> =
                serde_json::from_str(&mentions_raw).unwrap_or_default();
            Ok((
                scope_str,
                ScheduledReminderRow {
                    task_id,
                    short_id,
                    requester_id: r.get(3)?,
                    effective_tier: parse_trust_tier_db(&tier_str),
                    goal: r.get(5)?,
                    schedule_kind: r.get(6)?,
                    cron_expr: r.get(7)?,
                    tz_spec: r.get(8)?,
                    run_at: r.get(9)?,
                    fire_count: r.get::<_, i64>(10)?.max(0) as u32,
                    max_fires: r.get::<_, i64>(11)?.max(1) as u32,
                    expires_at: r.get(12)?,
                    mention_targets,
                },
            ))
        })?;
        for row in rows {
            let (scope_str, rem) = row?;
            if let Ok(sc) = ActiveScope::try_from(scope_str.clone())
                && self.firewall.is_verified_owner_private_scope(&sc)
            {
                out.push((scope_str, rem));
            }
        }
        Ok(out)
    }

    /// Operator-level cancellation of a `SCHEDULED` or `RUNNING` reminder by exact `task_id`
    /// (used by authenticated WebUI / CLI operator endpoints).
    pub fn cancel_reminder_by_admin(
        &self,
        task_id: &str,
        now_ts: i64,
    ) -> Result<bool, MemoryError> {
        let needle = task_id.trim();
        if needle.is_empty() {
            return Ok(false);
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let changed = conn.execute(
            "UPDATE worker_tasks SET status = 'CANCELLED', finished_at = ?1
             WHERE task_id = ?2 AND status IN ('SCHEDULED', 'RUNNING') AND run_at IS NOT NULL",
            params![now_ts, needle],
        )?;
        Ok(changed > 0)
    }

    /// Authorizes and cancels a `SCHEDULED` or in-flight `RUNNING` reminder in `scope` by full `task_id`
    /// or unique `short_id`. Returns the cancelled reminder's `(task_id, short_id, goal)`.
    pub fn cancel_reminder_authorized(
        &self,
        scope: &ActiveScope,
        reminder_id: &str,
        requester_id: &str,
        requester_tier: TrustTier,
        now_ts: i64,
    ) -> Result<(String, String, String), MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let scope_key = scope.to_key();
        let needle = reminder_id.trim();
        let owner_cross_platform = requester_tier == crate::core::types::TrustTier::Owner
            && self.firewall.is_verified_owner_private_scope(scope);
        let mut matches: Vec<(String, String, String, String, String, String)> = {
            let mut stmt = tx.prepare(
                "SELECT scope, task_id, short_id, requester_id, effective_tier, goal
                 FROM worker_tasks
                 WHERE scope = ?1 AND status IN ('SCHEDULED', 'RUNNING') AND run_at IS NOT NULL
                   AND (task_id = ?2 OR short_id = ?2)",
            )?;
            stmt.query_map(params![scope_key, needle], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?
        };
        if matches.is_empty() && owner_cross_platform {
            let mut stmt = tx.prepare(
                "SELECT scope, task_id, short_id, requester_id, effective_tier, goal
                 FROM worker_tasks
                 WHERE scope LIKE 'private/%/%' AND status IN ('SCHEDULED', 'RUNNING') AND run_at IS NOT NULL
                   AND (task_id = ?1 OR short_id = ?1)",
            )?;
            matches = stmt
                .query_map(params![needle], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                    ))
                })?
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .filter(|(rem_sc, ..)| {
                    ActiveScope::try_from(rem_sc.clone())
                        .ok()
                        .is_some_and(|sc| self.firewall.is_verified_owner_private_scope(&sc))
                })
                .collect();
        }
        if matches.is_empty() {
            return Err(MemoryError::PolicyViolation(format!(
                "no active reminder found matching `{needle}` in this chat"
            )));
        }
        if matches.len() > 1 {
            return Err(MemoryError::PolicyViolation(format!(
                "ambiguous reminder id `{needle}`; please specify the full task_id"
            )));
        }
        let (rem_scope_key, task_id, raw_short, owner_id, owner_tier_str, goal) = &matches[0];
        let owner_tier = parse_trust_tier_db(owner_tier_str);
        if !can_manage_reminder(requester_id, requester_tier, owner_id, owner_tier) {
            return Err(MemoryError::PolicyViolation(
                "permission denied: you may only cancel your own reminders (Trusted+ may manage lower/equal tier)".to_string(),
            ));
        }
        tx.execute(
            "UPDATE worker_tasks SET status = 'CANCELLED', finished_at = ?1
             WHERE task_id = ?2 AND scope = ?3",
            params![now_ts, task_id, rem_scope_key],
        )?;
        tx.commit()?;
        let short_id = if raw_short.trim().is_empty() {
            crate::skills::cron::derive_reminder_short_id(task_id)
        } else {
            raw_short.clone()
        };
        Ok((task_id.clone(), short_id, goal.clone()))
    }

    /// Authorizes and updates an active `SCHEDULED` reminder in `scope`, resolving schedule/TZ
    /// transitions atomically inside one transaction and preserving the deduplicated union of prior
    /// and updating `source_event_ids` so recalling either the original creation OR the update cancels cleanly.
    pub fn update_reminder_authorized(
        &self,
        spec: &ReminderUpdateSpec,
    ) -> Result<ScheduledReminderRow, MemoryError> {
        if spec.new_delay_secs.is_some() && spec.new_cron_expr.is_some() {
            return Err(MemoryError::PolicyViolation(
                "provide at most one of `delay_seconds` or `cron_expr` when updating".to_string(),
            ));
        }
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let scope_key = spec.scope.to_key();

        let needle = spec.reminder_id.trim();
        let owner_cross_platform = spec.requester_tier == crate::core::types::TrustTier::Owner
            && self.firewall.is_verified_owner_private_scope(&spec.scope);
        struct LoadedReminder {
            rem_scope_key: String,
            row: ScheduledReminderRow,
            prior_trigger_id: String,
            prior_sources_json: String,
        }
        let map_loaded_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<LoadedReminder> {
            let rem_scope_key: String = r.get(0)?;
            let task_id: String = r.get(1)?;
            let raw_short: String = r.get(2)?;
            let short_id = if raw_short.trim().is_empty() {
                crate::skills::cron::derive_reminder_short_id(&task_id)
            } else {
                raw_short
            };
            let tier_str: String = r.get(4)?;
            let mentions_raw: String = r.get(13)?;
            Ok(LoadedReminder {
                rem_scope_key,
                row: ScheduledReminderRow {
                    task_id,
                    short_id,
                    requester_id: r.get(3)?,
                    effective_tier: parse_trust_tier_db(&tier_str),
                    goal: r.get(5)?,
                    schedule_kind: r.get(6)?,
                    cron_expr: r.get(7)?,
                    tz_spec: r.get(8)?,
                    run_at: r.get(9)?,
                    fire_count: r.get::<_, i64>(10)?.max(0) as u32,
                    max_fires: r.get::<_, i64>(11)?.max(1) as u32,
                    expires_at: r.get(12)?,
                    mention_targets: serde_json::from_str(&mentions_raw).unwrap_or_default(),
                },
                prior_trigger_id: r.get::<_, String>(14).unwrap_or_default(),
                prior_sources_json: r.get::<_, String>(15).unwrap_or_else(|_| "[]".to_string()),
            })
        };
        let mut matches: Vec<LoadedReminder> = {
            let mut stmt = tx.prepare(
                "SELECT scope, task_id, short_id, requester_id, effective_tier, goal, schedule_kind,
                        cron_expr, tz_spec, COALESCE(run_at, 0), fire_count, max_fires, expires_at,
                        mention_targets_json, trigger_event_id, source_event_ids_json
                 FROM worker_tasks
                 WHERE scope = ?1 AND status = 'SCHEDULED' AND run_at IS NOT NULL
                   AND (task_id = ?2 OR short_id = ?2)",
            )?;
            stmt.query_map(params![scope_key, needle], map_loaded_row)?
                .collect::<Result<Vec<_>, _>>()?
        };
        if matches.is_empty() && owner_cross_platform {
            let mut stmt = tx.prepare(
                "SELECT scope, task_id, short_id, requester_id, effective_tier, goal, schedule_kind,
                        cron_expr, tz_spec, COALESCE(run_at, 0), fire_count, max_fires, expires_at,
                        mention_targets_json, trigger_event_id, source_event_ids_json
                 FROM worker_tasks
                 WHERE scope LIKE 'private/%/%' AND status = 'SCHEDULED' AND run_at IS NOT NULL
                   AND (task_id = ?1 OR short_id = ?1)",
            )?;
            matches = stmt
                .query_map(params![needle], map_loaded_row)?
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .filter(|lr| {
                    ActiveScope::try_from(lr.rem_scope_key.clone())
                        .ok()
                        .is_some_and(|sc| self.firewall.is_verified_owner_private_scope(&sc))
                })
                .collect();
        }
        if matches.is_empty() {
            return Err(MemoryError::PolicyViolation(format!(
                "no active scheduled reminder found matching `{needle}`"
            )));
        }
        if matches.len() > 1 {
            return Err(MemoryError::PolicyViolation(format!(
                "ambiguous reminder id `{needle}`; please specify the full task_id"
            )));
        }
        let LoadedReminder {
            rem_scope_key,
            mut row,
            prior_trigger_id,
            prior_sources_json,
        } = matches.into_iter().next().unwrap();
        if !can_manage_reminder(
            &spec.requester_id,
            spec.requester_tier,
            &row.requester_id,
            row.effective_tier,
        ) {
            return Err(MemoryError::PolicyViolation(
                "permission denied: you may only update your own reminders (Trusted+ may manage lower/equal tier)".to_string(),
            ));
        }

        // Verify prior provenance against the reminder's own `rem_scope_key` and updating burst
        // provenance against caller's `scope_key` so recalled messages never mutate reminders.
        let mut prior_sources: Vec<String> = Vec::new();
        let mut push_prior = |id: &str| {
            let trimmed = id.trim();
            if !trimmed.is_empty() && !prior_sources.iter().any(|s| s == trimmed) {
                prior_sources.push(trimmed.to_string());
            }
        };
        push_prior(&prior_trigger_id);
        if let Ok(prior_vec) = serde_json::from_str::<Vec<String>>(&prior_sources_json) {
            for s in &prior_vec {
                push_prior(s);
            }
        }
        verify_sources_not_recalled_in_tx(&tx, &rem_scope_key, &prior_sources)?;

        let mut new_sources: Vec<String> = Vec::new();
        let mut push_new = |id: &str| {
            let trimmed = id.trim();
            if !trimmed.is_empty() && !new_sources.iter().any(|s| s == trimmed) {
                new_sources.push(trimmed.to_string());
            }
        };
        push_new(&spec.trigger_event_id);
        for s in &spec.source_event_ids {
            push_new(s);
        }
        verify_sources_not_recalled_in_tx(&tx, &scope_key, &new_sources)?;

        let mut merged_sources = prior_sources;
        if rem_scope_key == scope_key {
            for s in new_sources {
                if !merged_sources.iter().any(|existing| existing == &s) {
                    merged_sources.push(s);
                }
            }
        }

        let eff_tz = match spec.new_tz_spec.as_deref() {
            Some(tz) => {
                crate::skills::cron::resolve_timezone(tz).map_err(MemoryError::PolicyViolation)?;
                tz.to_string()
            }
            None => row.tz_spec.clone(),
        };
        let max_horizon_secs = i64::from(spec.max_horizon_days.max(1)) * 86_400;
        let max_horizon_ms = max_horizon_secs.saturating_mul(1_000);
        let default_cron_max = spec.default_cron_max_fires.max(1);

        if let Some(delay) = spec.new_delay_secs {
            if !(10..=max_horizon_secs).contains(&delay) {
                return Err(MemoryError::PolicyViolation(format!(
                    "delay_seconds must be within 10..={max_horizon_secs}"
                )));
            }
            if spec.new_max_fires.is_some_and(|mf| mf > 1) {
                return Err(MemoryError::PolicyViolation(
                    "max_fires > 1 is only valid for recurring cron reminders".to_string(),
                ));
            }
            row.schedule_kind = "once".to_string();
            row.cron_expr = None;
            row.tz_spec = eff_tz;
            row.run_at = spec.now_ts.saturating_add(delay.saturating_mul(1_000));
            row.fire_count = 0;
            row.max_fires = 1;
            row.expires_at = None;
        } else if let Some(ref expr) = spec.new_cron_expr {
            let was_cron = row.schedule_kind == "cron";
            if !was_cron {
                let cron_scope_cnt: i64 = tx.query_row(
                    "SELECT COUNT(*) FROM worker_tasks
                     WHERE scope = ?1 AND status = 'SCHEDULED' AND schedule_kind = 'cron'",
                    params![rem_scope_key],
                    |r| r.get(0),
                )?;
                if cron_scope_cnt.max(0) as usize >= spec.max_cron_per_scope {
                    return Err(MemoryError::PolicyViolation(
                        "per-scope recurring cron reminder cap reached".to_string(),
                    ));
                }
                let cron_actor_cnt: i64 = tx.query_row(
                    "SELECT COUNT(*) FROM worker_tasks
                     WHERE scope = ?1 AND requester_id = ?2 AND status = 'SCHEDULED' AND schedule_kind = 'cron'",
                    params![rem_scope_key, row.requester_id],
                    |r| r.get(0),
                )?;
                if cron_actor_cnt.max(0) as usize >= spec.max_cron_per_actor {
                    return Err(MemoryError::PolicyViolation(
                        "per-actor recurring cron reminder cap reached".to_string(),
                    ));
                }
            }
            let first_run = crate::skills::cron::validate_cron_and_first_run(
                expr,
                &eff_tz,
                spec.now_ts,
                spec.min_cron_interval_secs,
            )
            .map_err(MemoryError::PolicyViolation)?;
            let exp_ms = spec.now_ts.saturating_add(max_horizon_ms);
            if first_run > exp_ms {
                return Err(MemoryError::PolicyViolation(format!(
                    "first cron occurrence exceeds max horizon ({} days)",
                    spec.max_horizon_days
                )));
            }
            if !was_cron {
                row.fire_count = 0;
                row.max_fires = spec
                    .new_max_fires
                    .unwrap_or(default_cron_max)
                    .clamp(1, default_cron_max);
            } else if let Some(mf) = spec.new_max_fires {
                let clamped = mf.clamp(1, default_cron_max);
                if clamped <= row.fire_count {
                    return Err(MemoryError::PolicyViolation(format!(
                        "max_fires ({clamped}) must exceed already-completed fire_count ({})",
                        row.fire_count
                    )));
                }
                row.max_fires = clamped;
            }
            row.schedule_kind = "cron".to_string();
            row.cron_expr = Some(expr.clone());
            row.tz_spec = eff_tz;
            row.run_at = first_run;
            row.expires_at = Some(exp_ms);
        } else {
            // Schedule kind & expression unchanged; handle timezone and/or max_fires updates cleanly.
            let tz_changed = spec.new_tz_spec.is_some();
            row.tz_spec = eff_tz;
            if tz_changed
                && row.schedule_kind == "cron"
                && let Some(ref expr) = row.cron_expr
            {
                let recomputed = crate::skills::cron::validate_cron_and_first_run(
                    expr,
                    &row.tz_spec,
                    spec.now_ts,
                    spec.min_cron_interval_secs,
                )
                .map_err(MemoryError::PolicyViolation)?;
                if row.expires_at.is_some_and(|exp| recomputed > exp) {
                    return Err(MemoryError::PolicyViolation(
                        "next cron occurrence in updated timezone exceeds reminder expiration"
                            .to_string(),
                    ));
                }
                row.run_at = recomputed;
            }
            if let Some(mf) = spec.new_max_fires {
                if row.schedule_kind != "cron" {
                    if mf > 1 {
                        return Err(MemoryError::PolicyViolation(
                            "max_fires > 1 is only valid for recurring cron reminders".to_string(),
                        ));
                    }
                    row.max_fires = 1;
                } else {
                    let clamped = mf.clamp(1, default_cron_max);
                    if clamped <= row.fire_count {
                        return Err(MemoryError::PolicyViolation(format!(
                            "max_fires ({clamped}) must exceed already-completed fire_count ({})",
                            row.fire_count
                        )));
                    }
                    row.max_fires = clamped;
                }
            }
        }

        if let Some(ref g) = spec.new_goal {
            row.goal = g.clone();
        }
        let sources_json =
            serde_json::to_string(&merged_sources).unwrap_or_else(|_| "[]".to_string());
        let keep_trigger = if prior_trigger_id.trim().is_empty() {
            spec.trigger_event_id.as_str()
        } else {
            prior_trigger_id.as_str()
        };
        tx.execute(
            "UPDATE worker_tasks
             SET trigger_event_id = ?1, source_event_ids_json = ?2, goal = ?3,
                 schedule_kind = ?4, cron_expr = ?5, tz_spec = ?6,
                 run_at = ?7, fire_count = ?8, max_fires = ?9, expires_at = ?10
             WHERE task_id = ?11 AND scope = ?12 AND status = 'SCHEDULED'",
            params![
                keep_trigger,
                sources_json,
                row.goal,
                row.schedule_kind,
                row.cron_expr,
                row.tz_spec,
                row.run_at,
                i64::from(row.fire_count),
                i64::from(row.max_fires),
                row.expires_at,
                row.task_id,
                rem_scope_key,
            ],
        )?;
        tx.commit()?;
        Ok(row)
    }

    /// CAS advancement for claimed (`status = 'RUNNING'`) reminders after delivery or staleness skip.
    /// Strict `WHERE task_id = ?1 AND status = 'RUNNING'` guarantees concurrent `Recall` or
    /// `cancel_reminder` (`status = 'CANCELLED'`) is NEVER overwritten or resurrected!
    pub fn advance_or_finish_reminder_cas(
        &self,
        task_id: &str,
        next_run_at: Option<i64>,
        increment_fire_count: bool,
        delivered_ok: bool,
        folded_result: Option<&str>,
        now_ts: i64,
    ) -> Result<bool, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let rows = if let Some(next_ms) = next_run_at {
            if delivered_ok {
                let fire_inc = if increment_fire_count { 1_i64 } else { 0_i64 };
                let last_fired = if increment_fire_count {
                    Some(now_ts)
                } else {
                    None
                };
                conn.execute(
                    "UPDATE worker_tasks
                     SET status = 'SCHEDULED',
                         run_at = ?1,
                         fire_count = fire_count + ?2,
                         last_fired_at = COALESCE(?3, last_fired_at),
                         consecutive_failures = 0,
                         folded_result = COALESCE(?4, folded_result)
                     WHERE task_id = ?5 AND status = 'RUNNING'",
                    params![next_ms, fire_inc, last_fired, folded_result, task_id],
                )?
            } else {
                // Transient delivery error on a recurring cron: backoff to next slot, fail permanently after 5 consecutive errors.
                conn.execute(
                    "UPDATE worker_tasks
                     SET status = CASE WHEN consecutive_failures + 1 >= 5 THEN 'FAILED' ELSE 'SCHEDULED' END,
                         run_at = CASE WHEN consecutive_failures + 1 >= 5 THEN run_at ELSE ?1 END,
                         consecutive_failures = consecutive_failures + 1,
                         finished_at = CASE WHEN consecutive_failures + 1 >= 5 THEN ?2 ELSE finished_at END,
                         folded_result = COALESCE(?3, folded_result)
                     WHERE task_id = ?4 AND status = 'RUNNING'",
                    params![next_ms, now_ts, folded_result, task_id],
                )?
            }
        } else {
            let final_status = if delivered_ok { "FOLDED" } else { "FAILED" };
            let fire_inc = if delivered_ok && increment_fire_count {
                1_i64
            } else {
                0_i64
            };
            conn.execute(
                "UPDATE worker_tasks
                 SET status = ?1,
                     fire_count = fire_count + ?2,
                     last_fired_at = CASE WHEN ?2 > 0 THEN ?3 ELSE last_fired_at END,
                     folded_result = ?4,
                     finished_at = ?3
                 WHERE task_id = ?5 AND status = 'RUNNING'",
                params![final_status, fire_inc, now_ts, folded_result, task_id],
            )?
        };
        Ok(rows > 0)
    }

    /// Returns `true` if `actor_id` has previously been seen in `scope` (either via `events` or `actor_aliases`).
    pub fn actor_exists_in_scope(
        &self,
        scope: &ActiveScope,
        actor_id: &str,
    ) -> Result<bool, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let scope_key = scope.to_key();
        let exists: bool = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM events WHERE scope = ?1 AND actor_id = ?2 LIMIT 1)
                 OR EXISTS(SELECT 1 FROM actor_aliases WHERE scope = ?1 AND actor_id = ?2 LIMIT 1)",
            params![scope_key, actor_id],
            |r| r.get(0),
        )?;
        Ok(exists)
    }

    /// Resolves the best known display name for `actor_id` within `scope` (latest `actor_aliases` or `events.actor_name`).
    pub fn resolve_actor_display_name(
        &self,
        scope: &ActiveScope,
        actor_id: &str,
    ) -> Result<Option<String>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let scope_key = scope.to_key();
        let alias: Option<String> = conn
            .query_row(
                "SELECT alias FROM actor_aliases
                 WHERE scope = ?1 AND actor_id = ?2
                 ORDER BY last_seen_at DESC LIMIT 1",
                params![scope_key, actor_id],
                |r| r.get(0),
            )
            .optional()?;
        if alias.as_deref().is_some_and(|s| !s.trim().is_empty()) {
            return Ok(alias);
        }
        let ev_name: Option<String> = conn
            .query_row(
                "SELECT actor_name FROM events
                 WHERE scope = ?1 AND actor_id = ?2 AND actor_name IS NOT NULL AND actor_name != ''
                 ORDER BY seq DESC LIMIT 1",
                params![scope_key, actor_id],
                |r| r.get(0),
            )
            .optional()?;
        Ok(ev_name)
    }

    pub fn finish_worker_task(
        &self,
        task_id: &str,
        status: &str,
        folded_result: Option<&str>,
        finished_at: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "UPDATE worker_tasks SET status = ?1, folded_result = ?2, finished_at = ?3
             WHERE task_id = ?4 AND status != 'CANCELLED'",
            params![status, folded_result, finished_at, task_id],
        )?;
        Ok(())
    }

    pub fn claim_due_reminders(&self, now_ts: i64) -> Result<Vec<DueReminder>, MemoryError> {
        self.claim_due_reminders_for_platform(now_ts, None)
    }

    pub fn claim_due_reminders_for_platform(
        &self,
        now_ts: i64,
        platform: Option<&str>,
    ) -> Result<Vec<DueReminder>, MemoryError> {
        self.claim_due_reminders_for_platform_filtered(now_ts, platform, None)
    }

    /// Claims up to 10 due `SCHEDULED` reminders for `platform`, skipping (WITHOUT claiming) any
    /// scope excluded by `live_allow_scopes` so shadow-excluded scopes never get stranded in `'RUNNING'`.
    pub fn claim_due_reminders_for_platform_filtered(
        &self,
        now_ts: i64,
        platform: Option<&str>,
        live_allow_scopes: Option<&HashSet<String>>,
    ) -> Result<Vec<DueReminder>, MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        type RawDueRow = (
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            Option<String>,
            String,
            i64,
            String,
            i64,
            i64,
            Option<i64>,
            i64,
        );
        let rows: Vec<RawDueRow> = {
            let mut stmt = tx.prepare(
                "SELECT task_id, short_id, scope, channel_id, requester_id, effective_tier, goal,
                        schedule_kind, cron_expr, tz_spec, COALESCE(run_at, 0),
                        mention_targets_json, fire_count, max_fires, expires_at, consecutive_failures
                 FROM worker_tasks
                 WHERE status = 'SCHEDULED' AND run_at IS NOT NULL AND run_at <= ?1
                   AND goal != '[REDACTED_BY_RECALL]'
                   AND (?2 IS NULL OR scope LIKE 'group/' || ?2 || '/%' OR scope LIKE 'private/' || ?2 || '/%')
                 ORDER BY run_at ASC LIMIT 50",
            )?;
            stmt.query_map(params![now_ts, platform], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                    r.get(7)?,
                    r.get(8)?,
                    r.get(9)?,
                    r.get(10)?,
                    r.get(11)?,
                    r.get(12)?,
                    r.get(13)?,
                    r.get(14)?,
                    r.get(15)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?
        };
        let mut out = Vec::new();
        for (
            task_id,
            raw_short,
            scope_str,
            channel_id,
            requester_id,
            tier_str,
            goal,
            schedule_kind,
            cron_expr,
            tz_spec,
            run_at,
            mentions_raw,
            fire_count,
            max_fires,
            expires_at,
            consecutive_failures,
        ) in rows
        {
            if out.len() >= 10 {
                break;
            }
            if let Ok(scope) = ActiveScope::try_from(scope_str) {
                if let Some(expected_plat) = platform
                    && scope.platform() != expected_plat
                {
                    continue;
                }
                if live_allow_scopes.is_some_and(|allow| !allow.contains(&scope.to_key())) {
                    continue;
                }
                let effective_tier = parse_trust_tier_db(&tier_str);
                tx.execute(
                    "UPDATE worker_tasks SET status = 'RUNNING' WHERE task_id = ?1",
                    params![task_id],
                )?;
                let short_id = if raw_short.trim().is_empty() {
                    crate::skills::cron::derive_reminder_short_id(&task_id)
                } else {
                    raw_short
                };
                let mention_targets: Vec<MentionTarget> =
                    serde_json::from_str(&mentions_raw).unwrap_or_default();
                out.push(DueReminder {
                    task_id,
                    short_id,
                    scope,
                    channel_id,
                    requester_id,
                    effective_tier,
                    goal,
                    schedule_kind,
                    cron_expr,
                    tz_spec,
                    run_at,
                    mention_targets,
                    fire_count: fire_count.max(0) as u32,
                    max_fires: max_fires.max(1) as u32,
                    expires_at,
                    consecutive_failures: consecutive_failures.max(0) as u32,
                });
            } else {
                tx.execute(
                    "UPDATE worker_tasks SET status = 'FAILED', finished_at = ?1 WHERE task_id = ?2",
                    params![now_ts, task_id],
                )?;
            }
        }
        tx.commit()?;
        Ok(out)
    }

    /// Startup crash recovery:
    /// - For interrupted recurring `cron` reminders (`status = 'RUNNING' AND schedule_kind = 'cron'`),
    ///   recomputes `next_cron_after(now_ts)` and restores `'SCHEDULED'` (or folds if expired).
    /// - Re-queues interrupted one-shot reminders (`status = 'RUNNING' AND run_at IS NOT NULL`) back to `'SCHEDULED'`.
    /// - Marks interrupted non-reminder slow tasks (`run_at IS NULL`) as `'FAILED'`.
    pub fn recover_stuck_worker_tasks(&self, now_ts: i64) -> Result<usize, MemoryError> {
        struct StuckCronRow {
            task_id: String,
            cron_expr: Option<String>,
            tz_spec: String,
            expires_at: Option<i64>,
            fire_count: i64,
            max_fires: i64,
        }
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let stuck_crons: Vec<StuckCronRow> = {
            let mut stmt = tx.prepare(
                "SELECT task_id, cron_expr, tz_spec, expires_at, fire_count, max_fires
                 FROM worker_tasks
                 WHERE status = 'RUNNING' AND schedule_kind = 'cron'",
            )?;
            stmt.query_map([], |r| {
                Ok(StuckCronRow {
                    task_id: r.get(0)?,
                    cron_expr: r.get(1)?,
                    tz_spec: r.get(2)?,
                    expires_at: r.get(3)?,
                    fire_count: r.get(4)?,
                    max_fires: r.get(5)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?
        };
        let mut cron_recovered = 0usize;
        for StuckCronRow {
            task_id: tid,
            cron_expr: expr_opt,
            tz_spec,
            expires_at,
            fire_count,
            max_fires,
        } in stuck_crons
        {
            let next_opt = expr_opt
                .as_deref()
                .and_then(|expr| crate::skills::cron::next_cron_after(expr, &tz_spec, now_ts).ok())
                .filter(|&next_ms| {
                    fire_count < max_fires && expires_at.is_none_or(|exp| next_ms <= exp)
                });
            if let Some(next_ms) = next_opt {
                tx.execute(
                    "UPDATE worker_tasks SET status = 'SCHEDULED', run_at = ?1 WHERE task_id = ?2",
                    params![next_ms, tid],
                )?;
            } else {
                tx.execute(
                    "UPDATE worker_tasks SET status = 'FOLDED', finished_at = ?1 WHERE task_id = ?2",
                    params![now_ts, tid],
                )?;
            }
            cron_recovered += 1;
        }
        let requeued = tx.execute(
            "UPDATE worker_tasks SET status = 'SCHEDULED'
             WHERE status = 'RUNNING' AND schedule_kind != 'cron' AND run_at IS NOT NULL",
            [],
        )?;
        let failed = tx.execute(
            "UPDATE worker_tasks SET status = 'FAILED', finished_at = ?1
             WHERE status = 'RUNNING' AND run_at IS NULL",
            params![now_ts],
        )?;
        tx.commit()?;
        Ok(cron_recovered + requeued + failed)
    }

    /// Counts currently scheduled reminders in `scope` to enforce anti-spam caps.
    pub fn count_scheduled_reminders(&self, scope: &ActiveScope) -> Result<usize, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let cnt: i64 = conn.query_row(
            "SELECT COUNT(*) FROM worker_tasks WHERE scope = ?1 AND status = 'SCHEDULED'",
            params![scope.to_key()],
            |r| r.get(0),
        )?;
        Ok(cnt.max(0) as usize)
    }

    /// Persists a Single-Turn Golden Snapshot eval summary into `eval_runs` for longitudinal regression audit.
    pub fn record_eval_run(
        &self,
        run_id: &str,
        label: &str,
        config_hash: &str,
        snapshot_count: usize,
        metrics_json: &str,
        created_at: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO eval_runs (run_id, label, config_hash, snapshot_count, metrics_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                run_id,
                label,
                config_hash,
                snapshot_count as i64,
                metrics_json,
                created_at,
            ],
        )?;
        Ok(())
    }

    /// Atomically appends a steering `event_id` to an active `worker_tasks.source_event_ids_json`
    /// so recalling EITHER the original trigger OR the mid-flight steering correction cancels & redacts cleanly.
    pub fn append_worker_task_source_event(
        &self,
        task_id: &str,
        event_id: &str,
    ) -> Result<bool, MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let raw: Option<String> = tx
            .query_row(
                "SELECT source_event_ids_json FROM worker_tasks WHERE task_id = ?1",
                params![task_id],
                |r| r.get(0),
            )
            .optional()?;
        let Some(existing_json) = raw else {
            return Ok(false);
        };
        let mut ids: Vec<String> = serde_json::from_str(&existing_json).unwrap_or_default();
        if !ids.iter().any(|x| x == event_id) {
            ids.push(event_id.to_string());
        }
        let next_json = serde_json::to_string(&ids).unwrap_or_else(|_| "[]".to_string());
        tx.execute(
            "UPDATE worker_tasks SET source_event_ids_json = ?1 WHERE task_id = ?2",
            params![next_json, task_id],
        )?;
        tx.commit()?;
        Ok(true)
    }

    /// Inserts a bounded `turn_traces` entry (7-day TTL, max 500 rows/scope, zero secrets)
    /// and indexes all contributing `source_event_ids` for exact O(1) atomic recall scrub.
    pub fn insert_turn_trace(&self, rec: &TurnTraceRecord) -> Result<(), MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        // Never insert trace for an already-recalled primary or source event.
        let mut all_sources = rec.source_event_ids.clone();
        if !rec.primary_event_id.is_empty()
            && !all_sources.iter().any(|s| s == &rec.primary_event_id)
        {
            all_sources.push(rec.primary_event_id.clone());
        }
        for eid in &all_sources {
            let recalled: bool = tx
                .query_row(
                    "SELECT EXISTS(
                        SELECT 1 FROM events WHERE scope = ?1 AND event_id = ?2 AND recalled_at IS NOT NULL
                        UNION ALL
                        SELECT 1 FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2
                    )",
                    params![rec.scope, eid],
                    |r| r.get(0),
                )
                .unwrap_or(false);
            if recalled {
                return Ok(());
            }
        }

        let lore_json = serde_json::to_string(&rec.lore_hits).unwrap_or_else(|_| "[]".into());
        let jargon_json = serde_json::to_string(&rec.jargon_hits).unwrap_or_else(|_| "[]".into());
        let fact_json = serde_json::to_string(&rec.fact_hits).unwrap_or_else(|_| "[]".into());
        let tools_json = serde_json::to_string(&rec.tools).unwrap_or_else(|_| "[]".into());
        tx.execute(
            "INSERT OR REPLACE INTO turn_traces (
                trace_id, ts, scope, frame_id, primary_event_id,
                gate_action, model_action, gate_prob, gate_entropy, downgrade_reason,
                decision_provider, decision_latency_ms, llm_profile,
                zone1_chars, zone2_chars, zone3_chars, zone4_chars,
                input_tokens, cached_tokens, output_tokens,
                lore_hits_json, jargon_hits_json, fact_hits_json, tools_json
             ) VALUES (
                ?1, ?2, ?3, ?4, ?5,
                ?6, ?7, ?8, ?9, ?10,
                ?11, ?12, ?13,
                ?14, ?15, ?16, ?17,
                ?18, ?19, ?20,
                ?21, ?22, ?23, ?24
             )",
            params![
                rec.trace_id,
                rec.ts,
                rec.scope,
                rec.frame_id,
                rec.primary_event_id,
                rec.gate_action,
                rec.model_action,
                rec.gate_prob,
                rec.gate_entropy,
                rec.downgrade_reason,
                rec.decision_provider,
                rec.decision_latency_ms as i64,
                rec.llm_profile,
                rec.zone1_chars as i64,
                rec.zone2_chars as i64,
                rec.zone3_chars as i64,
                rec.zone4_chars as i64,
                rec.input_tokens as i64,
                rec.cached_tokens as i64,
                rec.output_tokens as i64,
                lore_json,
                jargon_json,
                fact_json,
                tools_json,
            ],
        )?;
        for eid in &all_sources {
            tx.execute(
                "INSERT OR IGNORE INTO turn_trace_sources (scope, trace_id, event_id)
                 VALUES (?1, ?2, ?3)",
                params![rec.scope, rec.trace_id, eid],
            )?;
        }
        // Enforce 7-day TTL and max 500 rows per scope.
        let cutoff = rec.ts.saturating_sub(TURN_TRACE_TTL_MS);
        tx.execute("DELETE FROM turn_traces WHERE ts < ?1", params![cutoff])?;
        tx.execute(
            "DELETE FROM turn_traces
             WHERE scope = ?1 AND trace_id NOT IN (
                 SELECT trace_id FROM turn_traces
                 WHERE scope = ?1
                 ORDER BY ts DESC, rowid DESC
                 LIMIT ?2
             )",
            params![rec.scope, TURN_TRACE_MAX_PER_SCOPE],
        )?;
        tx.execute(
            "DELETE FROM turn_trace_sources
             WHERE trace_id NOT IN (SELECT trace_id FROM turn_traces)",
            [],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn list_turn_traces(
        &self,
        scope_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<TurnTraceRow>, MemoryError> {
        self.with_read_conn(|conn| list_turn_traces_conn(conn, scope_filter, limit))
    }

    /// Sets a persisted scope mute deadline (`muted_until_ms`) via `/mute <minutes>`.
    pub fn set_scope_mute(
        &self,
        scope: &ActiveScope,
        muted_until_ms: i64,
        muted_by: &str,
        now_ts: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO scope_mutes (scope, muted_until_ms, muted_by, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(scope) DO UPDATE SET
               muted_until_ms = excluded.muted_until_ms,
               muted_by = excluded.muted_by,
               updated_at = excluded.updated_at",
            params![scope.to_key(), muted_until_ms, muted_by, now_ts],
        )?;
        Ok(())
    }

    /// Clears a scope mute immediately via `/unmute`.
    pub fn clear_scope_mute(&self, scope: &ActiveScope) -> Result<bool, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let deleted = conn.execute(
            "DELETE FROM scope_mutes WHERE scope = ?1",
            params![scope.to_key()],
        )?;
        Ok(deleted > 0)
    }

    /// Returns active mute expiry timestamp (ms) if `scope` is currently muted at `now_ts`.
    pub fn get_scope_mute_until(
        &self,
        scope: &ActiveScope,
        now_ts: i64,
    ) -> Result<Option<i64>, MemoryError> {
        self.with_read_conn(|conn| {
            let until: Option<i64> = conn
                .query_row(
                    "SELECT muted_until_ms FROM scope_mutes WHERE scope = ?1 AND muted_until_ms > ?2",
                    params![scope.to_key(), now_ts],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(until)
        })
    }
}

pub(in crate::memory) fn list_turn_traces_conn(
    conn: &Connection,
    scope_filter: Option<&str>,
    limit: usize,
) -> Result<Vec<TurnTraceRow>, MemoryError> {
    let clamped_limit = limit.clamp(1, 200) as i64;
    let scope_param = scope_filter.map(str::trim).filter(|s| !s.is_empty());
    let mut stmt = conn.prepare(
        "SELECT trace_id, ts, scope, frame_id, primary_event_id,
                gate_action, model_action, gate_prob, gate_entropy, downgrade_reason,
                decision_provider, decision_latency_ms, llm_profile,
                zone1_chars, zone2_chars, zone3_chars, zone4_chars,
                input_tokens, cached_tokens, output_tokens,
                lore_hits_json, jargon_hits_json, fact_hits_json, tools_json
         FROM turn_traces
         WHERE (?1 IS NULL OR scope = ?1)
         ORDER BY ts DESC, rowid DESC
         LIMIT ?2",
    )?;
    let rows = stmt
        .query_map(params![scope_param, clamped_limit], |r| {
            let input_tokens: i64 = r.get(17)?;
            let cached_tokens: i64 = r.get(18)?;
            let cache_hit_pct = if input_tokens > 0 {
                (cached_tokens as f64 / input_tokens as f64) * 100.0
            } else {
                0.0
            };
            let parse_vec =
                |s: String| -> Vec<String> { serde_json::from_str(&s).unwrap_or_default() };
            Ok(TurnTraceRow {
                trace_id: r.get(0)?,
                ts: r.get(1)?,
                scope: r.get(2)?,
                frame_id: r.get(3)?,
                primary_event_id: r.get(4)?,
                gate_action: r.get(5)?,
                model_action: r.get(6)?,
                gate_prob: r.get(7)?,
                gate_entropy: r.get(8)?,
                downgrade_reason: r.get(9)?,
                decision_provider: r.get(10)?,
                decision_latency_ms: r.get::<_, i64>(11)?.max(0) as u64,
                llm_profile: r.get(12)?,
                zone1_chars: r.get(13)?,
                zone2_chars: r.get(14)?,
                zone3_chars: r.get(15)?,
                zone4_chars: r.get(16)?,
                input_tokens,
                cached_tokens,
                output_tokens: r.get(19)?,
                cache_hit_pct,
                lore_hits: parse_vec(r.get(20)?),
                jargon_hits: parse_vec(r.get(21)?),
                fact_hits: parse_vec(r.get(22)?),
                tools: parse_vec(r.get(23)?),
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

pub(in crate::memory) fn list_gate_decisions_conn(
    conn: &Connection,
) -> Result<Vec<GateDecisionRow>, MemoryError> {
    let mut stmt = conn.prepare(
        "SELECT decision_id, ts, scope, provider, model_action, final_action, model_prob,
                entropy, raw_probs_json, gate_bias, mentions_bot, degraded, latency_ms, shadow, label, posture
         FROM gate_decisions ORDER BY decision_id ASC",
    )?;
    let rows = stmt
        .query_map([], |r| {
            let raw_json: String = r.get(8)?;
            let raw_probs: HashMap<String, f64> =
                serde_json::from_str(&raw_json).unwrap_or_default();
            Ok(GateDecisionRow {
                decision_id: r.get(0)?,
                ts: r.get(1)?,
                scope_key: r.get(2)?,
                provider: r.get(3)?,
                model_action: r.get(4)?,
                final_action: r.get(5)?,
                model_prob: r.get(6)?,
                entropy: r.get(7)?,
                raw_probs,
                gate_bias: r.get(9)?,
                mentions_bot: r.get(10)?,
                degraded: r.get(11)?,
                latency_ms: r.get::<_, i64>(12)?.max(0) as u64,
                shadow: r.get(13)?,
                label: r.get(14)?,
                posture: r.get(15)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

pub(in crate::memory) fn sample_unlabeled_gate_decisions_conn(
    conn: &Connection,
    per_stratum: usize,
) -> Result<Vec<GateDecisionSample>, MemoryError> {
    let mut picked: Vec<(i64, i64, String, String, String, f64, String)> = Vec::new();
    for clause in ["final_action <> 'IGNORE'", "final_action = 'IGNORE'"] {
        let mut stmt = conn.prepare(&format!(
            "SELECT decision_id, ts, scope, model_action, final_action, model_prob, event_ids_json
             FROM gate_decisions WHERE label IS NULL AND {clause}
             ORDER BY RANDOM() LIMIT ?1"
        ))?;
        let rows = stmt
            .query_map(params![per_stratum as i64], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        picked.extend(rows);
    }

    let mut msg_stmt = conn.prepare(
        "SELECT COALESCE(e.actor_name, e.actor_id), e.text_content, e.payload_json, e.reply_to_id,
                CASE WHEN e.reply_to_id IS NOT NULL AND (
                    EXISTS(SELECT 1 FROM events r WHERE r.scope = e.scope AND r.event_id = e.reply_to_id AND r.recalled_at IS NOT NULL)
                    OR EXISTS(SELECT 1 FROM recall_tombstones rt WHERE rt.scope = e.scope AND rt.event_id = e.reply_to_id)
                ) THEN 1 ELSE 0 END
         FROM events e
         WHERE e.scope = ?1 AND e.event_id = ?2 AND e.recalled_at IS NULL",
    )?;
    let mut out = Vec::with_capacity(picked.len());
    for (decision_id, ts, scope_key, model_action, final_action, model_prob, ids_json) in picked {
        let event_ids: Vec<String> = serde_json::from_str(&ids_json).unwrap_or_default();
        let mut messages = Vec::new();
        for event_id in &event_ids {
            if let Some((speaker, text_opt, payload_json, reply_to_id, reply_recalled)) = msg_stmt
                .query_row(params![scope_key, event_id], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, Option<String>>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, Option<String>>(3)?,
                        r.get::<_, i64>(4)?,
                    ))
                })
                .optional()?
            {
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
                    render_event_plain_summary(text_opt.as_deref(), &atts, rc.as_ref(), fc.as_ref())
                };
                if let Some(text) = rendered {
                    messages.push(GateSampleMessage { speaker, text });
                }
            }
        }
        // Nothing left to judge once every message in the frame has been recalled.
        if messages.is_empty() {
            continue;
        }
        out.push(GateDecisionSample {
            decision_id,
            ts,
            scope: scope_key,
            model_action,
            final_action,
            model_prob,
            messages,
            label: None,
        });
    }
    Ok(out)
}
