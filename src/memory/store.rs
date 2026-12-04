use crate::core::types::{
    ActiveScope, ActorStance, ActorStanceTag, AffectLevel, ChatTurn, InboundEvent,
    InjectedMemoryContext, IntradayHighlight, MemoryScope, RecallResult, RoomTempoTag,
    StanceReason, TempoState, TranscriptHit, WikiChunkHit, WikiFilename,
};
use crate::harness::firewall::{ScopeFirewall, SecurityError, escape_xml_text};
use jieba_rs::Jieba;
use rusqlite::{Connection, OptionalExtension, params};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;

const SCHEMA_SQL: &str = include_str!("../../docs/schemas/events.sql");

/// Process-wide shared `Jieba` dictionary instance.
/// `Jieba` is immutable and `Send + Sync` after initialization; sharing it avoids
/// re-decompressing and parsing the embedded Chinese lexicon on every store creation/test.
fn shared_jieba() -> Arc<Jieba> {
    static SHARED_JIEBA: OnceLock<Arc<Jieba>> = OnceLock::new();
    Arc::clone(SHARED_JIEBA.get_or_init(|| Arc::new(Jieba::new())))
}

#[derive(Debug, Clone)]
pub struct SampledDreamEvent {
    pub seq: i64,
    pub actor_id: String,
    pub actor_name: String,
    pub trust_tier: String,
    pub salience: f64,
    pub text: String,
}

#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("security error: {0}")]
    Security(#[from] SecurityError),
    #[error("CAS conflict on {path}: expected sha256 `{expected}`, found `{actual}`")]
    CasConflict {
        path: String,
        expected: String,
        actual: String,
    },
    #[error("invalid evidence reference `{0}` not belonging to scope `{1}`")]
    InvalidEvidenceRef(i64, String),
    #[error("memory policy violation: {0}")]
    PolicyViolation(String),
}

/// Explicit CAS precondition distinguishing unchecked writes, brand-new files (`ExpectAbsent`),
/// and existing files (`ExpectSha`) so concurrent human file creation is NEVER silently clobbered!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CasExpectation<'a> {
    Unchecked,
    ExpectAbsent,
    ExpectSha(&'a str),
}

impl<'a> CasExpectation<'a> {
    pub fn from_read_sha(sha: Option<&'a str>) -> Self {
        match sha {
            Some(s) => Self::ExpectSha(s),
            None => Self::ExpectAbsent,
        }
    }
}

/// Zero-Split-Brain Scoped Memory Store:
/// - SQLite owns immutable `events` + mechanical state (`room_tempo`, `actor_stance`, `worker_tasks`).
/// - Disk Scoped Markdown (`data/memory/`) owns distilled long-term memory.
/// - `wiki_blobs`, `wiki_snapshots`, `wiki_chunks`, `wiki_chunks_fts` are 100% derived read-only projections.
/// - Lock order invariant: ALWAYS acquire `disk_io_lock` BEFORE `conn` to eliminate disk/DB TOCTOU without deadlocks.
pub struct ScopedMemoryStore {
    disk_io_lock: Mutex<()>,
    conn: Mutex<Connection>,
    wiki_root: PathBuf,
    jieba: Arc<Jieba>,
    firewall: ScopeFirewall,
    mtime_cache: Mutex<HashMap<PathBuf, SystemTime>>,
}

impl ScopedMemoryStore {
    pub fn open(
        db_path: impl AsRef<Path>,
        wiki_root: impl AsRef<Path>,
        firewall: ScopeFirewall,
    ) -> Result<Self, MemoryError> {
        if let Some(parent) = db_path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir_all(wiki_root.as_ref())?;
        let conn = Connection::open(db_path)?;
        conn.execute_batch(SCHEMA_SQL)?;
        let store = Self {
            disk_io_lock: Mutex::new(()),
            conn: Mutex::new(conn),
            wiki_root: wiki_root.as_ref().to_path_buf(),
            jieba: shared_jieba(),
            firewall,
            mtime_cache: Mutex::new(HashMap::new()),
        };
        let _ = store.sync_disk_wiki(&MemoryScope::SelfPublic);
        Ok(store)
    }

    pub fn open_in_memory(
        wiki_root: impl AsRef<Path>,
        firewall: ScopeFirewall,
    ) -> Result<Self, MemoryError> {
        fs::create_dir_all(wiki_root.as_ref())?;
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(SCHEMA_SQL)?;
        let store = Self {
            disk_io_lock: Mutex::new(()),
            conn: Mutex::new(conn),
            wiki_root: wiki_root.as_ref().to_path_buf(),
            jieba: shared_jieba(),
            firewall,
            mtime_cache: Mutex::new(HashMap::new()),
        };
        let _ = store.sync_disk_wiki(&MemoryScope::SelfPublic);
        Ok(store)
    }

    pub fn segment_text(&self, text: &str) -> String {
        let tokens = self.jieba.cut_for_search(text, true);
        tokens
            .into_iter()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Idempotent insert: duplicate `event_id` redeliveries safely return the existing `seq`.
    pub fn append_inbound_event(
        &self,
        event: &InboundEvent,
        salience: f64,
    ) -> Result<i64, MemoryError> {
        let text_seg = event.text.as_deref().map(|t| self.segment_text(t));
        let payload = serde_json::json!({
            "mentions_bot": event.mentions_bot,
            "target_event_id": event.target_event_id,
            "attachments": event.attachments,
        })
        .to_string();

        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let changed = conn.execute(
            "INSERT OR IGNORE INTO events (event_id, ts, platform, scope, channel_id, actor_id, actor_name, trust_tier, event_type, reply_to_id, text_content, text_segmented, payload_json, salience)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                event.event_id,
                event.ts,
                event.platform,
                event.scope.to_key(),
                event.channel_id,
                event.actor_id,
                event.actor_name,
                event.trust_tier.as_str(),
                event.kind.as_str(),
                event.reply_to_event_id,
                event.text,
                text_seg,
                payload,
                salience,
            ],
        )?;
        if changed > 0 {
            Ok(conn.last_insert_rowid())
        } else {
            let existing: i64 = conn.query_row(
                "SELECT seq FROM events WHERE event_id = ?1",
                params![event.event_id],
                |r| r.get(0),
            )?;
            Ok(existing)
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
        self.append_internal_event(
            scope,
            channel_id,
            "bot_reply",
            "OWNER",
            reply_to_id,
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
        let placeholder = format!("[bot_artifact: {compact_summary}]");
        self.append_internal_event(
            scope,
            channel_id,
            "bot_reply",
            "OWNER",
            reply_to_id,
            &placeholder,
            ts,
        )
    }

    /// Persists folded slow-worker conclusion with the requester's `effective_tier` (capped at `TRUSTED`,
    /// NEVER `'OWNER'`) so indirect web-doc prompt injection cannot gain Owner trust in `events`.
    pub fn append_worker_fold(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        reply_to_id: Option<&str>,
        requester_tier: crate::core::types::TrustTier,
        folded_summary: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        let capped = requester_tier.min(crate::core::types::TrustTier::Trusted);
        self.append_internal_event(
            scope,
            channel_id,
            "worker_fold",
            capped.as_str(),
            reply_to_id,
            folded_summary,
            ts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn append_internal_event(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        event_type: &str,
        trust_tier: &str,
        reply_to_id: Option<&str>,
        text: &str,
        ts: i64,
    ) -> Result<i64, MemoryError> {
        let event_id = format!("{event_type}-{}", uuid::Uuid::new_v4());
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO events (event_id, ts, platform, scope, channel_id, actor_id, actor_name, trust_tier, event_type, reply_to_id, text_content, text_segmented, payload_json, salience)
             VALUES (?1, ?2, ?3, ?4, ?5, 'just-martin', 'Martin', ?6, ?7, ?8, ?9, NULL, '{}', 0.1)",
            params![
                event_id,
                ts,
                scope.platform(),
                scope.to_key(),
                channel_id,
                trust_tier,
                event_type,
                reply_to_id,
                text,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub fn update_event_salience(&self, seq: i64, salience: f64) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "UPDATE events SET salience = MAX(salience, ?1) WHERE seq = ?2",
            params![salience, seq],
        )?;
        Ok(())
    }

    /// Returns the latest `seq` observed in `scope` (or `0` if empty), used for dual-clock lazy decay.
    pub fn latest_scope_seq(&self, scope: &ActiveScope) -> Result<i64, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let seq: i64 = conn.query_row(
            "SELECT COALESCE(MAX(seq), 0) FROM events WHERE scope = ?1",
            params![scope.to_key()],
            |r| r.get(0),
        )?;
        Ok(seq)
    }

    /// Applies an in-place message edit to an existing non-recalled `'message'` event owned by `editor_actor_id`.
    /// Fires `trg_events_bu` + `trg_events_au` so `events_fts` stays synchronized, and NEVER resurrects recalled messages.
    pub fn apply_message_edit(
        &self,
        scope: &ActiveScope,
        target_event_id: &str,
        editor_actor_id: &str,
        new_text: &str,
    ) -> Result<bool, MemoryError> {
        let text_seg = self.segment_text(new_text);
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let changed = conn.execute(
            "UPDATE events
             SET text_content = ?1, text_segmented = ?2
             WHERE scope = ?3
               AND event_id = ?4
               AND event_type = 'message'
               AND actor_id = ?5
               AND recalled_at IS NULL",
            params![
                new_text,
                text_seg,
                scope.to_key(),
                target_event_id,
                editor_actor_id,
            ],
        )?;
        Ok(changed > 0)
    }

    /// Accurately checks whether `reply_to_event_id` actually belongs to `just-martin`
    /// (fixes false positives when group member A quotes group member B).
    pub fn is_reply_to_bot(
        &self,
        scope: &ActiveScope,
        reply_to_event_id: &str,
    ) -> Result<bool, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let actor: Option<String> = conn
            .query_row(
                "SELECT actor_id FROM events WHERE scope = ?1 AND event_id = ?2",
                params![scope.to_key(), reply_to_event_id],
                |r| r.get(0),
            )
            .optional()?;
        Ok(actor.as_deref() == Some("just-martin"))
    }

    /// Two-stage Cascade Recall Tombstone (serialized under `disk_io_lock` to prevent Dreaming TOCTOU!):
    /// 1. Wipes `events.text_content`/`text_segmented` + sets `recalled_at` (fires BEFORE UPDATE FTS delete).
    /// 2. Precisely parses `ev:<seq1,seq2>` via `extract_ev_refs` (with word-boundary check!)
    ///    and atomically updates `wiki_blobs` / `wiki_snapshots` / `wiki_chunks` inside a SQLite transaction.
    pub fn tombstone_recall(
        &self,
        scope: &ActiveScope,
        target_event_id: &str,
        now_ts: i64,
    ) -> Result<Option<i64>, MemoryError> {
        let _io_guard = self.disk_io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let scope_key = scope.to_key();
        let target_seq: Option<i64> = {
            let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            let seq: Option<i64> = conn
                .query_row(
                    "SELECT seq FROM events WHERE scope = ?1 AND event_id = ?2",
                    params![scope_key, target_event_id],
                    |row| row.get(0),
                )
                .optional()?;
            if let Some(s) = seq {
                conn.execute(
                    "UPDATE events SET text_content = NULL, text_segmented = NULL, recalled_at = ?1 WHERE seq = ?2",
                    params![now_ts, s],
                )?;
            }
            // Scrub any derived verbatim fragments referencing `target_event_id` (actor_stance snippet, worker_fold, worker_tasks)
            conn.execute(
                "DELETE FROM actor_stance WHERE scope = ?1 AND event_id = ?2",
                params![scope_key, target_event_id],
            )?;
            conn.execute(
                "UPDATE events SET text_content = NULL, text_segmented = NULL, recalled_at = ?1
                 WHERE scope = ?2 AND event_type = 'worker_fold' AND reply_to_id = ?3",
                params![now_ts, scope_key, target_event_id],
            )?;
            conn.execute(
                "UPDATE worker_tasks SET goal = '[REDACTED_BY_RECALL]', folded_result = '[REDACTED_BY_RECALL]'
                 WHERE scope = ?1 AND trigger_event_id = ?2",
                params![scope_key, target_event_id],
            )?;
            seq
        };

        if let Some(seq) = target_seq {
            let scope_dir = self.scope_dir(&scope.as_memory_scope());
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
                            // Drop line if it cites this recalled event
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
                        tx.execute(
                            "UPDATE wiki_blobs SET content = '[REDACTED_BY_RECALL]', redacted_at = ?1 WHERE sha256 = ?2",
                            params![now_ts, old_sha],
                        )?;
                        let snap_seq = latest_scope_seq(&tx, &scope.as_memory_scope())?;
                        self.record_snapshot_and_chunks_in_tx(
                            &tx,
                            &scope.as_memory_scope(),
                            fname,
                            snap_seq,
                            &new_sha,
                            &cleaned,
                            "recall_scrub",
                            now_ts,
                        )?;
                        tx.commit()?;
                    }
                }
            }

            // Redact ALL historical `wiki_blobs` snapshots in this scope that also cite `ev:<seq>`
            // (eliminates time-travel recall leakage even when a newer Dreaming edit superseded the file!).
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
        Ok(target_seq)
    }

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

    /// Atomic CAS write for Dreaming (serialized under `disk_io_lock` to eliminate recall TOCTOU!):
    /// - Supports explicit `CasExpectation` (`ExpectAbsent` prevents clobbering newly created human files).
    /// - Enforces zero-trust `<!-- pin -->` reassembly AND strips any forged non-human pins.
    /// - Enforces `INDEX.md` length cap (`<= 2400` chars) AFTER pin reassembly.
    /// - Enforces `ev:<seq>` provenance & trust_tier guardrails (`event_type = 'message'`, `>= Member`)
    ///   on all newly added/modified `[fact ...]` lines without breaking pre-existing human-authored lines.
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
        self.firewall.assert_write_allowed(
            source_scope,
            actor_tier,
            target_scope,
            explicit_owner_public_update,
        )?;

        let _io_guard = self.disk_io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let dir = self.scope_dir(target_scope);
        fs::create_dir_all(&dir)?;
        let path = dir.join(filename.as_str());

        let existing = if path.exists() {
            Some(fs::read_to_string(&path)?)
        } else {
            None
        };

        match expected_base {
            CasExpectation::Unchecked => {}
            CasExpectation::ExpectAbsent => {
                if let Some(ref cur) = existing {
                    return Err(MemoryError::CasConflict {
                        path: path.display().to_string(),
                        expected: "<absent>".to_string(),
                        actual: sha256_hex(cur),
                    });
                }
            }
            CasExpectation::ExpectSha(expected) => {
                let actual = existing.as_deref().map(sha256_hex).unwrap_or_default();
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
        let final_content = match existing.as_deref() {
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
            .as_deref()
            .map(|old| old.lines().map(str::trim).collect())
            .unwrap_or_default();

        if let MemoryScope::Active(active) = target_scope {
            let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            // 1. Verify EVERY cited ev:<seq> exists in this scope as a non-recalled `'message'`
            //    (blocks citing `bot_reply` with OWNER tier to launder hallucinations!)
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
            // 2. Enforce that EVERY newly added/modified line:
            //    (a) is NOT a MINJA / MemoryGraft persona-override imperative directive;
            //    (b) if tagged `[fact`, carries >= 1 valid `ev:<seq>` from `event_type = 'message'` with `trust_tier >= MEMBER`.
            //    Pre-existing verbatim human-authored lines (including inside `<!-- pin -->`) are exempt!
            for line in final_content.lines() {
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
                        let tier_str: Option<String> = conn
                            .query_row(
                                "SELECT trust_tier FROM events WHERE seq = ?1 AND scope = ?2 AND event_type = 'message' AND recalled_at IS NULL",
                                params![seq, active.to_key()],
                                |r| r.get(0),
                            )
                            .optional()?;
                        match tier_str.as_deref() {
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

        atomic_write_windows_safe(&path, &final_content)?;
        self.invalidate_mtime_cache(&path);
        let new_sha = sha256_hex(&final_content);

        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let snap_seq = latest_scope_seq(&tx, target_scope)?;
        self.record_snapshot_and_chunks_in_tx(
            &tx,
            target_scope,
            filename,
            snap_seq,
            &new_sha,
            &final_content,
            "dreaming",
            now_epoch_ms(),
        )?;
        tx.commit()?;
        Ok(new_sha)
    }

    pub fn get_injected_context(
        &self,
        active_scope: &ActiveScope,
        as_of_seq: Option<i64>,
        active_actor_ids: &[String],
    ) -> Result<InjectedMemoryContext, MemoryError> {
        if as_of_seq.is_none() {
            let _ = self.sync_disk_wiki(&MemoryScope::SelfPublic);
            let _ = self.sync_disk_wiki(&active_scope.as_memory_scope());
        }

        let self_index =
            self.read_wiki_text(&MemoryScope::SelfPublic, WikiFilename::Index, as_of_seq)?;
        let scope_index = self.read_wiki_text(
            &active_scope.as_memory_scope(),
            WikiFilename::Index,
            as_of_seq,
        )?;

        let mut active_speaker_cards = Vec::new();
        if active_scope.is_group() && !active_actor_ids.is_empty() {
            let people_md = self.read_wiki_text(
                &active_scope.as_memory_scope(),
                WikiFilename::People,
                as_of_seq,
            )?;
            let sections = parse_people_sections(&people_md);
            for actor_id in active_actor_ids.iter().take(4) {
                if let Some(card) = sections.get(actor_id) {
                    active_speaker_cards.push(card.clone());
                }
            }
        }

        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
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
            "SELECT seq, ts, COALESCE(actor_name, actor_id), text_content
             FROM events
             WHERE scope = ?1 AND seq > ?2 AND seq <= ?3
               AND salience >= 1.0 AND recalled_at IS NULL AND text_content IS NOT NULL
             ORDER BY seq DESC LIMIT 8",
        )?;
        let intraday_highlights = stmt
            .query_map(
                params![active_scope.to_key(), last_dreamed_seq, max_seq],
                |r| {
                    Ok(IntradayHighlight {
                        seq: r.get(0)?,
                        ts: r.get(1)?,
                        actor_name: r.get(2)?,
                        text: r.get(3)?,
                    })
                },
            )?
            .collect::<Result<Vec<_>, _>>()?;

        Ok(InjectedMemoryContext {
            self_index,
            scope_index,
            active_speaker_cards,
            intraday_highlights,
        })
    }

    pub fn recall(
        &self,
        active_scope: &ActiveScope,
        query: &str,
        as_of_seq: Option<i64>,
        limit: usize,
    ) -> Result<RecallResult, MemoryError> {
        if as_of_seq.is_none() {
            let _ = self.sync_disk_wiki(&MemoryScope::SelfPublic);
            let _ = self.sync_disk_wiki(&active_scope.as_memory_scope());
        }

        let seg_query = self.segment_text(query);
        let fts_expr = build_safe_fts_or_query(&seg_query);
        if fts_expr.is_empty() {
            return Ok(RecallResult::default());
        }

        let allowed: Vec<String> = self
            .firewall
            .allowed_read_scopes(active_scope)
            .into_iter()
            .map(|s| s.to_key())
            .collect();
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let max_seq = as_of_seq.unwrap_or(i64::MAX);
        let s0 = allowed.first().cloned().unwrap_or_default();
        let s1 = allowed.get(1).cloned().unwrap_or_else(|| s0.clone());

        let wiki_chunks = if let Some(seq_cap) = as_of_seq {
            // Historical point-in-time recall: read ONLY snapshots with `at_seq <= seq_cap` (zero time-travel leakage!)
            let terms: Vec<String> = seg_query
                .split_whitespace()
                .map(|w| {
                    w.chars()
                        .filter(|c| c.is_alphanumeric() || *c == '_')
                        .collect::<String>()
                        .to_lowercase()
                })
                .filter(|w| !w.is_empty())
                .take(10)
                .collect();
            let mut snap_stmt = conn.prepare(
                "SELECT s.filename, b.content
                 FROM wiki_snapshots s
                 JOIN wiki_blobs b ON b.sha256 = s.sha256
                 WHERE s.scope IN (?1, ?2)
                   AND b.redacted_at IS NULL
                   AND s.at_seq = (
                       SELECT MAX(s2.at_seq)
                       FROM wiki_snapshots s2
                       WHERE s2.scope = s.scope AND s2.filename = s.filename AND s2.at_seq <= ?3
                   )",
            )?;
            let snaps: Vec<(String, String)> = snap_stmt
                .query_map(params![s0, s1, seq_cap], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<Result<Vec<_>, _>>()?;
            let mut scored: Vec<(usize, WikiChunkHit)> = Vec::new();
            for (fname, content) in snaps {
                for (heading, body) in split_markdown_chunks(&content) {
                    let hay = format!("{heading} {body}").to_lowercase();
                    let hits = terms.iter().filter(|t| hay.contains(t.as_str())).count();
                    if hits > 0 {
                        scored.push((
                            hits,
                            WikiChunkHit {
                                filename: fname.clone(),
                                heading,
                                excerpt: body,
                            },
                        ));
                    }
                }
            }
            scored.sort_by_key(|a| std::cmp::Reverse(a.0));
            scored.into_iter().take(limit).map(|(_, h)| h).collect()
        } else {
            let mut wiki_stmt = conn.prepare(
                "SELECT wc.filename, wc.heading, wc.raw_excerpt
                 FROM wiki_chunks_fts fts
                 JOIN wiki_chunks wc ON wc.chunk_id = fts.rowid
                 WHERE wiki_chunks_fts MATCH ?1
                   AND wc.scope IN (?2, ?3)
                 ORDER BY bm25(wiki_chunks_fts)
                 LIMIT ?4",
            )?;
            wiki_stmt
                .query_map(params![fts_expr, s0, s1, limit as i64], |r| {
                    Ok(WikiChunkHit {
                        filename: r.get(0)?,
                        heading: r.get(1)?,
                        excerpt: r.get(2)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?
        };

        let mut ev_stmt = conn.prepare(
            "SELECT e.seq, e.event_id, e.ts, COALESCE(e.actor_name, e.actor_id), e.text_content
             FROM events_fts fts
             JOIN events e ON e.seq = fts.rowid
             WHERE events_fts MATCH ?1
               AND e.scope = ?2
               AND e.seq <= ?3
               AND e.recalled_at IS NULL
               AND e.text_content IS NOT NULL
             ORDER BY bm25(events_fts)
             LIMIT ?4",
        )?;
        let transcript_excerpts = ev_stmt
            .query_map(
                params![fts_expr, active_scope.to_key(), max_seq, limit as i64],
                |r| {
                    Ok(TranscriptHit {
                        seq: r.get(0)?,
                        event_id: r.get(1)?,
                        ts: r.get(2)?,
                        actor_name: r.get(3)?,
                        text: r.get(4)?,
                    })
                },
            )?
            .collect::<Result<Vec<_>, _>>()?;

        Ok(RecallResult {
            wiki_chunks,
            transcript_excerpts,
        })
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
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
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
                   AND event_type IN ('message', 'bot_reply', 'compaction', 'worker_fold')
                   AND text_content IS NOT NULL",
                params![active_scope.to_key(), anchor_seq, max_seq],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0)
            .max(0) as usize;

        // Chunked step offset: advances by `step` (e.g. 40 for cap=60) ONLY when `total > cap`,
        // guaranteeing latest messages are NEVER truncated while keeping Prefix KV-Cache stable for 40 events!
        let step = ((cap * 2) / 3).max(1);
        let offset = if total > cap {
            ((total - cap - 1) / step + 1) * step
        } else {
            0
        };

        let mut stmt = conn.prepare(
            "SELECT event_type, COALESCE(actor_name, actor_id), actor_id, trust_tier, event_id, platform, text_content
             FROM events
             WHERE scope = ?1 AND seq >= ?2 AND seq <= ?3 AND recalled_at IS NULL
               AND event_type IN ('message', 'bot_reply', 'compaction', 'worker_fold')
               AND text_content IS NOT NULL
             ORDER BY seq ASC LIMIT ?4 OFFSET ?5",
        )?;

        let raw_turns: Vec<ChatTurn> = stmt
            .query_map(
                params![
                    active_scope.to_key(),
                    anchor_seq,
                    max_seq,
                    cap as i64,
                    offset as i64
                ],
                |r| {
                    let ev_type: String = r.get(0)?;
                    let actor_name: String = r.get(1)?;
                    let actor_id: String = r.get(2)?;
                    let tier: String = r.get(3)?;
                    let event_id: String = r.get(4)?;
                    let platform: String = r.get(5)?;
                    let text: String = r.get(6)?;
                    if ev_type == "bot_reply" {
                        Ok(ChatTurn {
                            role: "assistant".to_string(),
                            content: text,
                        })
                    } else if ev_type == "compaction" || ev_type == "worker_fold" {
                        Ok(ChatTurn {
                            role: "user".to_string(),
                            content: format!("<{ev_type}>{}</{ev_type}>", escape_xml_text(&text)),
                        })
                    } else {
                        let clean_name: String = actor_name
                            .chars()
                            .filter(|c| !matches!(c, '\r' | '\n'))
                            .take(32)
                            .collect();
                        Ok(ChatTurn {
                            role: "user".to_string(),
                            content: format!(
                                "<msg id=\"{}\" uid=\"{}:{}\" tier=\"{}\" name=\"{}\">{}</msg>",
                                escape_xml_text(&event_id),
                                escape_xml_text(&platform),
                                escape_xml_text(&actor_id),
                                escape_xml_text(&tier),
                                escape_xml_text(&clean_name),
                                escape_xml_text(&text),
                            ),
                        })
                    }
                },
            )?
            .collect::<Result<Vec<_>, _>>()?;

        // Merge consecutive turns of the same role (required by Anthropic Messages API & keeps group bursts clean)
        let mut merged: Vec<ChatTurn> = Vec::with_capacity(raw_turns.len());
        for turn in raw_turns {
            if let Some(last) = merged.last_mut()
                && last.role == turn.role
            {
                last.content.push('\n');
                last.content.push_str(&turn.content);
                continue;
            }
            merged.push(turn);
        }
        Ok(merged)
    }

    pub fn load_room_tempo(
        &self,
        scope: &ActiveScope,
        now_ts: i64,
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
        Ok(row.unwrap_or_else(|| TempoState::neutral(now_ts, 0)))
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
        Ok(row)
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

    pub fn count_recent_bot_replies(
        &self,
        scope: &ActiveScope,
        since_ts: i64,
    ) -> Result<u32, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let cnt: i64 = conn.query_row(
            "SELECT COUNT(*) FROM events WHERE scope = ?1 AND event_type = 'bot_reply' AND ts >= ?2",
            params![scope.to_key(), since_ts],
            |r| r.get(0),
        )?;
        Ok(cnt.max(0) as u32)
    }

    // ========================================================================
    // Offline Dreaming Helpers (Neighborhood Sampling, Cursors, Raw+SHA, Audit)
    // ========================================================================

    pub fn list_scopes_with_undreamed_events(&self) -> Result<Vec<ActiveScope>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT DISTINCT e.scope
             FROM events e
             LEFT JOIN dream_cursors d ON d.scope = e.scope
             WHERE e.scope != 'self'
               AND e.event_type = 'message'
               AND e.recalled_at IS NULL
               AND e.salience >= 0.5
               AND e.seq > COALESCE(d.last_dreamed_seq, 0)",
        )?;
        let raw_scopes: Vec<String> = stmt
            .query_map([], |r| r.get(0))?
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

    pub fn advance_dream_cursor(
        &self,
        scope: &ActiveScope,
        last_seq: i64,
        now_ts: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO dream_cursors (scope, last_dreamed_seq, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(scope) DO UPDATE SET last_dreamed_seq = MAX(last_dreamed_seq, excluded.last_dreamed_seq), updated_at = excluded.updated_at",
            params![scope.to_key(), last_seq, now_ts],
        )?;
        Ok(())
    }

    /// Samples high-salience (`>= 0.5`) anchor events CHRONOLOGICALLY (`ORDER BY seq ASC LIMIT max_anchors`)
    /// after `after_seq`, fetching bounded `[anchor-3, anchor+5]` same-scope neighborhoods via indexed queries.
    /// Returns `(ordered_events, cursor_watermark_seq)` so cursor advancement NEVER skips un-sampled high-salience events!
    pub fn sample_dreaming_neighborhoods(
        &self,
        scope: &ActiveScope,
        after_seq: i64,
        max_anchors: usize,
    ) -> Result<(Vec<SampledDreamEvent>, i64), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let scope_key = scope.to_key();

        let mut anchor_stmt = conn.prepare(
            "SELECT seq FROM events
             WHERE scope = ?1 AND seq > ?2 AND event_type = 'message'
               AND recalled_at IS NULL AND salience >= 0.5
             ORDER BY seq ASC LIMIT ?3",
        )?;
        let anchors: Vec<i64> = anchor_stmt
            .query_map(params![scope_key, after_seq, max_anchors as i64], |r| {
                r.get(0)
            })?
            .collect::<Result<Vec<_>, _>>()?;
        if anchors.is_empty() {
            return Ok((Vec::new(), after_seq));
        }

        // Exact cursor watermark = last anchor in this chronological page (guarantees zero skipped anchors!)
        let cursor_watermark = *anchors.last().unwrap_or(&after_seq);

        let mut prev_stmt = conn.prepare(
            "SELECT seq, actor_id, COALESCE(actor_name, actor_id), trust_tier, salience, text_content
             FROM events
             WHERE scope = ?1 AND seq <= ?2 AND event_type = 'message'
               AND recalled_at IS NULL AND text_content IS NOT NULL
             ORDER BY seq DESC LIMIT 4",
        )?;
        let mut next_stmt = conn.prepare(
            "SELECT seq, actor_id, COALESCE(actor_name, actor_id), trust_tier, salience, text_content
             FROM events
             WHERE scope = ?1 AND seq > ?2 AND event_type = 'message'
               AND recalled_at IS NULL AND text_content IS NOT NULL
             ORDER BY seq ASC LIMIT 5",
        )?;

        let mut dedup: std::collections::BTreeMap<i64, SampledDreamEvent> =
            std::collections::BTreeMap::new();
        for anchor_seq in &anchors {
            let prev_rows = prev_stmt
                .query_map(params![scope_key, anchor_seq], |r| {
                    Ok(SampledDreamEvent {
                        seq: r.get(0)?,
                        actor_id: r.get(1)?,
                        actor_name: r.get(2)?,
                        trust_tier: r.get(3)?,
                        salience: r.get(4)?,
                        text: r.get(5)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
            for ev in prev_rows {
                dedup.insert(ev.seq, ev);
            }
            let next_rows = next_stmt
                .query_map(params![scope_key, anchor_seq], |r| {
                    Ok(SampledDreamEvent {
                        seq: r.get(0)?,
                        actor_id: r.get(1)?,
                        actor_name: r.get(2)?,
                        trust_tier: r.get(3)?,
                        salience: r.get(4)?,
                        text: r.get(5)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
            for ev in next_rows {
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

    // ========================================================================
    // Slow-Brain Worker Tasks & Intraday Scheduled Reminders
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    pub fn insert_worker_task(
        &self,
        task_id: &str,
        scope: &ActiveScope,
        trigger_event_id: &str,
        requester_id: &str,
        effective_tier: crate::core::types::TrustTier,
        goal: &str,
        skills_loaded_json: &str,
        status: &str,
        run_at: Option<i64>,
        created_at: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO worker_tasks (task_id, scope, trigger_event_id, requester_id, effective_tier, goal, skills_loaded, status, run_at, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                task_id,
                scope.to_key(),
                trigger_event_id,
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

    pub fn finish_worker_task(
        &self,
        task_id: &str,
        status: &str,
        folded_result: Option<&str>,
        finished_at: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "UPDATE worker_tasks SET status = ?1, folded_result = ?2, finished_at = ?3 WHERE task_id = ?4",
            params![status, folded_result, finished_at, task_id],
        )?;
        Ok(())
    }

    pub fn claim_due_reminders(
        &self,
        now_ts: i64,
    ) -> Result<Vec<(String, ActiveScope, String)>, MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let rows: Vec<(String, String, String)> = {
            let mut stmt = tx.prepare(
                "SELECT task_id, scope, goal FROM worker_tasks
                 WHERE status = 'SCHEDULED' AND run_at IS NOT NULL AND run_at <= ?1
                 ORDER BY run_at ASC LIMIT 10",
            )?;
            stmt.query_map(params![now_ts], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
                .collect::<Result<Vec<_>, _>>()?
        };
        let mut out = Vec::new();
        for (task_id, scope_str, goal) in rows {
            if let Ok(scope) = ActiveScope::try_from(scope_str) {
                tx.execute(
                    "UPDATE worker_tasks SET status = 'RUNNING' WHERE task_id = ?1",
                    params![task_id],
                )?;
                out.push((task_id, scope, goal));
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

    /// Startup crash recovery: transitions orphaned `'RUNNING'` worker tasks to `'FAILED'`
    /// so interrupted jobs never remain permanently stuck.
    pub fn recover_stuck_worker_tasks(&self, now_ts: i64) -> Result<usize, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let count = conn.execute(
            "UPDATE worker_tasks SET status = 'FAILED', finished_at = ?1 WHERE status = 'RUNNING'",
            params![now_ts],
        )?;
        Ok(count)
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

    fn invalidate_mtime_cache(&self, path: &Path) {
        self.mtime_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(path);
    }

    fn scope_dir(&self, scope: &MemoryScope) -> PathBuf {
        match scope {
            MemoryScope::SelfPublic => self.wiki_root.join("self"),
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
            let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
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
            return Ok(content.unwrap_or_default());
        }

        let path = self.scope_dir(scope).join(filename.as_str());
        if path.exists() {
            Ok(fs::read_to_string(path)?)
        } else {
            Ok(String::new())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_snapshot_and_chunks_in_tx(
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
        for (heading, body) in split_markdown_chunks(content) {
            let seg = self.segment_text(&format!("{heading} {body}"));
            tx.execute(
                "INSERT INTO wiki_chunks (scope, filename, heading, raw_excerpt, text_segmented, source_sha256)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![scope.to_key(), filename.as_str(), heading, body, seg, sha],
            )?;
        }
        Ok(())
    }
}

fn latest_scope_seq(
    tx: &rusqlite::Transaction<'_>,
    scope: &MemoryScope,
) -> Result<i64, rusqlite::Error> {
    match scope {
        MemoryScope::SelfPublic => {
            tx.query_row("SELECT COALESCE(MAX(seq), 0) FROM events", [], |r| r.get(0))
        }
        MemoryScope::Active(active) => tx.query_row(
            "SELECT COALESCE(MAX(seq), 0) FROM events WHERE scope = ?1",
            params![active.to_key()],
            |r| r.get(0),
        ),
    }
}

fn sha256_hex(s: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    hex::encode(hasher.finalize())
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

fn atomic_write_windows_safe(path: &Path, content: &str) -> Result<(), std::io::Error> {
    let tmp_path = path.with_extension(format!("tmp.{}", uuid::Uuid::new_v4()));
    {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(content.as_bytes())?;
        f.sync_all()?;
    }
    let backoffs = [20_u64, 60, 180];
    for (idx, delay) in backoffs.iter().enumerate() {
        match fs::rename(&tmp_path, path) {
            Ok(()) => return Ok(()),
            Err(e) if idx + 1 < backoffs.len() => {
                let _ = e;
                std::thread::sleep(Duration::from_millis(*delay));
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(e);
            }
        }
    }
    Ok(())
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

fn split_markdown_chunks(md: &str) -> Vec<(String, String)> {
    let mut chunks = Vec::new();
    let mut heading = "top".to_string();
    let mut buf = Vec::new();

    for line in md.lines() {
        if line.starts_with("## ") || line.starts_with("# ") {
            let body = buf.join("\n").trim().to_string();
            if !body.is_empty() {
                chunks.push((heading.clone(), body));
            }
            heading = line.trim_start_matches('#').trim().to_string();
            buf.clear();
        } else {
            buf.push(line.to_string());
        }
    }
    let body = buf.join("\n").trim().to_string();
    if !body.is_empty() {
        chunks.push((heading, body));
    }
    chunks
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

fn build_safe_fts_or_query(segmented: &str) -> String {
    let terms: Vec<String> = segmented
        .split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric() || *c == '_')
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .take(10)
        .map(|w| format!("\"{w}\""))
        .collect();
    terms.join(" OR ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::{InboundEventKind, TrustTier};
    use tempfile::tempdir;

    #[test]
    fn recall_uses_exact_ev_ref_matching_and_does_not_clobber_ev10_or_miss_multi_ref() {
        let dir = tempdir().unwrap();
        let store =
            ScopedMemoryStore::open_in_memory(dir.path(), ScopeFirewall::default()).unwrap();
        let group = ActiveScope::group("qq", "1001").unwrap();

        let mut seqs = Vec::new();
        for i in 1..=12 {
            let ev = InboundEvent {
                event_id: format!("ev-{i}"),
                seq: None,
                ts: 1_000 + i,
                platform: "qq".into(),
                scope: group.clone(),
                channel_id: "1001".into(),
                actor_id: "u1".into(),
                actor_name: "老王".into(),
                trust_tier: TrustTier::Member,
                kind: InboundEventKind::Message,
                text: Some(format!("测试消息第{i}条 奶茶")),
                reply_to_event_id: None,
                target_event_id: None,
                mentions_bot: false,
                attachments: vec![],
            };
            seqs.push(store.append_inbound_event(&ev, 0.5).unwrap());
        }
        // Idempotent redelivery returns same seq without crashing
        let dup = InboundEvent {
            event_id: "ev-1".into(),
            seq: None,
            ts: 1_001,
            platform: "qq".into(),
            scope: group.clone(),
            channel_id: "1001".into(),
            actor_id: "u1".into(),
            actor_name: "老王".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: Some("duplicate".into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: false,
            attachments: vec![],
        };
        assert_eq!(store.append_inbound_event(&dup, 0.5).unwrap(), seqs[0]);

        let wiki = format!(
            "# Lore\n- 保留行 [fact | ev:{}]\n- 待删双证行 [claim | ev:{},{}]\n",
            seqs[9], seqs[4], seqs[0]
        );
        store
            .atomic_write_wiki_with_cas(
                &group.as_memory_scope(),
                TrustTier::Trusted,
                &group.as_memory_scope(),
                WikiFilename::Lore,
                CasExpectation::ExpectAbsent,
                &wiki,
                false,
            )
            .unwrap();

        // Also seed an actor_stance snippet, a worker_fold, and a worker_task referencing ev-1
        store
            .save_actor_stance(
                &group,
                "u1",
                &ActorStance {
                    tag: ActorStanceTag::Warm,
                    level: AffectLevel::clamped(1),
                    reason: StanceReason::Banter,
                    snippet: "测试消息第1条 奶茶".into(),
                    event_id: "ev-1".into(),
                    updated_ts: 1_001,
                    updated_seq: seqs[0],
                },
            )
            .unwrap();
        store
            .append_worker_fold(
                &group,
                "1001",
                Some("ev-1"),
                TrustTier::Member,
                "敏感折叠结论",
                1_002,
            )
            .unwrap();
        store
            .insert_worker_task(
                "wt-ev1",
                &group,
                "ev-1",
                "u1",
                TrustTier::Member,
                "敏感原始目标",
                "[]",
                "FOLDED",
                None,
                1_002,
            )
            .unwrap();

        // Recalling ev-1 (seq=1) MUST scrub `ev:5,1`, actor_stance, worker_fold, worker_tasks AND NOT touch `ev:10`!
        store.tombstone_recall(&group, "ev-1", 5_000).unwrap();
        let disk = fs::read_to_string(
            dir.path()
                .join("groups")
                .join("qq")
                .join("1001")
                .join("lore.md"),
        )
        .unwrap();
        assert!(
            disk.contains("保留行"),
            "ev:10 must NOT be clobbered by recalling ev:1"
        );
        assert!(
            !disk.contains("待删双证行"),
            "multi-ref ev:5,1 MUST be scrubbed"
        );
        assert!(
            store.load_actor_stance(&group, "u1").unwrap().is_none(),
            "recalled event's actor_stance snippet must be wiped!"
        );
        let turns_after = store.load_zone3_transcript_turns(&group, 60, None).unwrap();
        assert!(
            !turns_after
                .iter()
                .any(|t| t.content.contains("敏感折叠结论")),
            "worker_fold referencing recalled event must be wiped!"
        );
    }

    #[test]
    fn zone3_merges_consecutive_user_turns_and_is_reply_to_bot_is_accurate() {
        let dir = tempdir().unwrap();
        let store =
            ScopedMemoryStore::open_in_memory(dir.path(), ScopeFirewall::default()).unwrap();
        let group = ActiveScope::group("qq", "2001").unwrap();

        for (id, text) in [("m1", "第一句 & <script>"), ("m2", "第二句")] {
            let ev = InboundEvent {
                event_id: id.into(),
                seq: None,
                ts: 1_000,
                platform: "qq".into(),
                scope: group.clone(),
                channel_id: "2001".into(),
                actor_id: "u1".into(),
                actor_name: "老王".into(),
                trust_tier: TrustTier::Member,
                kind: InboundEventKind::Message,
                text: Some(text.into()),
                reply_to_event_id: None,
                target_event_id: None,
                mentions_bot: false,
                attachments: vec![],
            };
            store.append_inbound_event(&ev, 0.1).unwrap();
        }
        store
            .append_bot_reply(&group, "2001", Some("m2"), "收到", 2_000)
            .unwrap();

        let turns = store.load_zone3_transcript_turns(&group, 60, None).unwrap();
        assert_eq!(
            turns.len(),
            2,
            "two consecutive user msgs must merge into 1 user turn"
        );
        assert_eq!(turns[0].role, "user");
        assert!(turns[0].content.contains("&amp; &lt;script&gt;"));
        assert_eq!(turns[1].role, "assistant");

        // Replying to m1 (group member) is NOT replying to bot!
        assert!(!store.is_reply_to_bot(&group, "m1").unwrap());
    }

    #[test]
    fn zone3_chunked_step_window_never_goes_blind_after_60_events_and_preserves_prefix() {
        let dir = tempdir().unwrap();
        let store =
            ScopedMemoryStore::open_in_memory(dir.path(), ScopeFirewall::default()).unwrap();
        let group = ActiveScope::group("qq", "4004").unwrap();

        let mut seq_at_61 = 0_i64;
        for i in 1..=75 {
            let seq = store
                .append_inbound_event(
                    &InboundEvent {
                        event_id: format!("m-{i}"),
                        seq: None,
                        ts: 1_000 + i,
                        platform: "qq".into(),
                        scope: group.clone(),
                        channel_id: "4004".into(),
                        actor_id: "u1".into(),
                        actor_name: "老王".into(),
                        trust_tier: TrustTier::Member,
                        kind: InboundEventKind::Message,
                        text: Some(format!("消息内容-{i}")),
                        reply_to_event_id: None,
                        target_event_id: None,
                        mentions_bot: false,
                        attachments: vec![],
                    },
                    0.1,
                )
                .unwrap();
            if i == 61 {
                seq_at_61 = seq;
            }
        }

        // At 61 events, step-window rolls by 40 -> starts at m-41 and includes m-61
        let turns_61 = store
            .load_zone3_transcript_turns(&group, 60, Some(seq_at_61))
            .unwrap();
        assert!(turns_61[0].content.contains("id=\"m-41\""));
        assert!(turns_61[0].content.contains("id=\"m-61\""));

        // At 75 events, prefix STILL starts at m-41 (100% Prefix KV-Cache hit!) AND includes latest m-75!
        let turns_75 = store.load_zone3_transcript_turns(&group, 60, None).unwrap();
        assert!(
            turns_75[0].content.contains("id=\"m-41\""),
            "prefix must remain anchored at step boundary!"
        );
        assert!(
            turns_75[0].content.contains("id=\"m-75\""),
            "latest message #75 must NEVER be truncated!"
        );
        assert!(!turns_75[0].content.contains("id=\"m-40\""));
    }

    #[test]
    fn tombstone_recall_redacts_historical_wiki_blobs_and_edit_syncs_fts_safely() {
        let dir = tempdir().unwrap();
        let store =
            ScopedMemoryStore::open_in_memory(dir.path(), ScopeFirewall::default()).unwrap();
        let group = ActiveScope::group("qq", "5005").unwrap();

        let seq1 = store
            .append_inbound_event(
                &InboundEvent {
                    event_id: "e-secret".into(),
                    seq: None,
                    ts: 1_000,
                    platform: "qq".into(),
                    scope: group.clone(),
                    channel_id: "5005".into(),
                    actor_id: "u1".into(),
                    actor_name: "老王".into(),
                    trust_tier: TrustTier::Member,
                    kind: InboundEventKind::Message,
                    text: Some("临时口令是 BANANA-42".into()),
                    reply_to_event_id: None,
                    target_event_id: None,
                    mentions_bot: false,
                    attachments: vec![],
                },
                0.9,
            )
            .unwrap();

        // Snapshot 1 at seq1 cites ev:seq1
        let sha1 = store
            .atomic_write_wiki_with_cas(
                &group.as_memory_scope(),
                TrustTier::Trusted,
                &group.as_memory_scope(),
                WikiFilename::Lore,
                CasExpectation::ExpectAbsent,
                &format!("# Lore\n- 老王口令 BANANA-42 [fact | ev:{seq1}]\n"),
                false,
            )
            .unwrap();

        // Add seq2 and overwrite Lore (so disk file no longer mentions ev:seq1, but snapshot 1 still does!)
        let seq2 = store
            .append_inbound_event(
                &InboundEvent {
                    event_id: "e-next".into(),
                    seq: None,
                    ts: 2_000,
                    platform: "qq".into(),
                    scope: group.clone(),
                    channel_id: "5005".into(),
                    actor_id: "u1".into(),
                    actor_name: "老王".into(),
                    trust_tier: TrustTier::Member,
                    kind: InboundEventKind::Message,
                    text: Some("今天去吃火锅".into()),
                    reply_to_event_id: None,
                    target_event_id: None,
                    mentions_bot: false,
                    attachments: vec![],
                },
                0.5,
            )
            .unwrap();

        store
            .atomic_write_wiki_with_cas(
                &group.as_memory_scope(),
                TrustTier::Trusted,
                &group.as_memory_scope(),
                WikiFilename::Lore,
                CasExpectation::ExpectSha(&sha1),
                &format!("# Lore\n- 群里约吃火锅 [fact | ev:{seq2}]\n"),
                false,
            )
            .unwrap();

        // Recall e-secret -> MUST redact historical snapshot 1 blob so as_of_seq=seq1 returns ZERO hits!
        store.tombstone_recall(&group, "e-secret", 3_000).unwrap();
        let hist_recall = store.recall(&group, "BANANA", Some(seq1), 5).unwrap();
        assert!(
            hist_recall.wiki_chunks.is_empty(),
            "historical wiki_blob citing recalled event must be redacted!"
        );

        // Editing a recalled message MUST NOT resurrect it, and another user cannot spoof-edit u1's message
        assert!(
            !store
                .apply_message_edit(&group, "e-secret", "u1", "企图复活")
                .unwrap()
        );
        assert!(
            !store
                .apply_message_edit(&group, "e-next", "evil", "伪造编辑")
                .unwrap()
        );
        // Legitimate same-actor edit updates both transcript and FTS5
        assert!(
            store
                .apply_message_edit(&group, "e-next", "u1", "改去吃烤肉了")
                .unwrap()
        );
        let old_hit = store.recall(&group, "火锅", None, 5).unwrap();
        assert!(old_hit.transcript_excerpts.is_empty());
        let new_hit = store.recall(&group, "烤肉", None, 5).unwrap();
        assert_eq!(new_hit.transcript_excerpts.len(), 1);
        assert!(new_hit.transcript_excerpts[0].text.contains("烤肉"));
    }
}
