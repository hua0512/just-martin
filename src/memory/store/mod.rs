mod approvals;
mod artifacts;
mod continuity;
mod events;
mod facts;
mod followups;
mod recall;
mod skills;
mod tasks;
#[cfg(test)]
mod tests;
mod wakeup;
mod wiki;

pub(in crate::memory) use approvals::list_pending_approvals_conn;
pub use approvals::{
    ApprovalClaimOutcome, DEFAULT_APPROVAL_TTL_MS, NewPendingApproval, PendingApprovalRow,
    PendingApprovalSummary, generate_short_id_8hex,
};
pub use artifacts::{
    ArtifactKind, ArtifactRow, MAX_HTML_ARTIFACT_BYTES, MAX_OUTBOUND_FILE_BYTES,
    MAX_OUTBOUND_IMAGE_BYTES, MAX_OUTBOUND_VOICE_BYTES, is_silk_v3, read_confined_outbound_bytes,
    scope_artifact_hash, scoped_media_dir, sniff_audio_mime,
};
pub(in crate::memory) use artifacts::{get_artifact_by_slug_conn, list_artifacts_conn};
pub(in crate::memory) use skills::list_skill_metrics_conn;
pub use skills::{
    NewSkillTrajectory, SkillMetricRow, SkillOrigin, SkillStatus, SkillTrajectoryRow,
};
pub(in crate::memory) use wakeup::list_wakeup_jobs_conn;
pub use wakeup::{NewWakeupJob, WakeupJobKind, WakeupJobRow, normalized_output_sha256};

pub use continuity::{BotStatement, SelfClaim, SelfClaimInput};
pub(in crate::memory) use facts::list_memory_facts_conn;
pub use facts::{
    EntityAliasInput, EpistemicBadge, FactAdminAction, FactAdminMutationResult, FactBatchSummary,
    FactCardinality, FactOpInput, FactOpKind, FactRecallOptions, FactRecallResult, FactStatus,
    MemoryFactRow, PendingFactEmbed, RecalledFact, TemporalScope, detect_queried_predicate,
    format_epoch_ym, normalize_alias_key, normalize_predicate, parse_iso_to_epoch_ms,
    render_zone4_recalled_facts, slugify_entity,
};
pub use followups::{ChatLine, FollowupPlan, MAX_PENDING_FOLLOWUPS, NewFollowup};
pub(crate) use recall::strip_mentions;
pub use recall::{format_dense_recall_query, should_expand_context};
pub use tasks::{TurnTraceRecord, TurnTraceRow};
pub(in crate::memory) use tasks::{
    list_gate_decisions_conn, list_turn_traces_conn, sample_unlabeled_gate_decisions_conn,
};
pub(crate) use wiki::split_markdown_chunks_for_file;
pub use wiki::{
    extract_ev_refs, format_wiki_embed_text, parse_people_sections, preserve_pin_blocks,
    strip_provenance_for_embedding,
};

use crate::config::Zone3Format;
use crate::core::types::{
    ActiveScope, ActorStance, ActorStanceTag, AffectLevel, AttachmentKind, AttachmentRef, ChatTurn,
    ForwardContext, InboundEvent, InjectedMemoryContext, IntradayHighlight, MemoryScope,
    MentionTarget, RecallResult, ReplyContext, RoomTempoTag, StanceReason, TempoState,
    TranscriptHit, TrustTier, WikiChunkHit, WikiFilename,
};
use crate::harness::firewall::{
    ScopeFirewall, SecurityError, escape_xml_text, format_compact_date_md, format_compact_msg_ts,
    format_compact_time_hm, format_time_gap_divider, render_event_plain_summary,
    render_rich_msg_compact_with_ts, render_rich_msg_xml_with_ts,
};
use crate::memory::embedding::cosine_i8_unit;
use jieba_rs::Jieba;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;
use tokio::sync::Notify;

/// Persisted `SingleActorLoopGuard` row `(scope_key, actor_id, streak, cooldown_until, updated_ts)`.
pub type LoopGuardRow = (String, String, u32, i64, i64);

/// One Stage 1 gate decision as written to the `gate_decisions` measurement log.
#[derive(Debug, Clone)]
pub struct GateDecisionRecord {
    pub ts: i64,
    pub scope_key: String,
    pub frame_id: String,
    pub primary_event_id: String,
    /// Decision-eligible events the classifier was shown.
    pub event_ids: Vec<String>,
    pub provider: String,
    /// The classifier's own calibrated choice.
    pub model_action: String,
    /// What the turn actually did after the urgency bypass and System 0 hard gates.
    pub final_action: String,
    pub model_prob: f64,
    pub entropy: f64,
    pub raw_probs: HashMap<String, f64>,
    pub gate_bias: f64,
    pub mentions_bot: bool,
    pub degraded: Option<String>,
    pub latency_ms: u64,
    pub shadow: bool,
    /// `socialPosture` of the persona that was asked.
    pub posture: String,
}

/// A logged gate decision without message text, as read back for reporting & Platt fitting.
#[derive(Debug, Clone)]
pub struct GateDecisionRow {
    pub decision_id: i64,
    pub ts: i64,
    pub scope_key: String,
    pub provider: String,
    pub model_action: String,
    pub final_action: String,
    pub model_prob: f64,
    pub entropy: f64,
    pub raw_probs: HashMap<String, f64>,
    pub gate_bias: f64,
    pub mentions_bot: bool,
    pub degraded: Option<String>,
    pub latency_ms: u64,
    pub shadow: bool,
    pub label: Option<String>,
    pub posture: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GateSampleMessage {
    pub speaker: String,
    pub text: String,
}

/// One line of a `gate-export` file: a decision plus the messages it was made on, with a
/// `label` field for a human to fill in (`"respond"` or `"silent"`) before `gate-import`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GateDecisionSample {
    pub decision_id: i64,
    #[serde(default)]
    pub ts: i64,
    #[serde(default)]
    pub scope: String,
    #[serde(default)]
    pub model_action: String,
    #[serde(default)]
    pub final_action: String,
    #[serde(default)]
    pub model_prob: f64,
    #[serde(default)]
    pub messages: Vec<GateSampleMessage>,
    pub label: Option<String>,
}

/// One `persona_drift_state` row: `(scope_key, reply_turns, pending_corrective, updated_ts)`.
pub type PersonaDriftRow = (String, u32, Option<String>, i64);

const SCHEMA_SQL: &str = include_str!("../../../docs/schemas/events.sql");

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
    pub ts: i64,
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
    #[error("plugin migration error: {0}")]
    Migration(#[from] martin_kernel::MigrationError),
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

/// Caller-aware filter distinguishing `Zone4Prompt` (deduplicating Zone 2 `INDEX.md`, active
/// speaker `people.md` cards, Zone 3 transcript window, and intraday highlights) from
/// `StandaloneTool` (`SlowWorker::memory_recall`, which does NOT receive Zone 2/3 and therefore
/// must still be able to read `INDEX.md`, `people.md`, and recent events).
#[derive(Debug, Clone, Default)]
pub struct RecallFilter {
    pub exclude_index_md: bool,
    pub exclude_people_actor_ids: Vec<String>,
    pub exclude_events_from_seq: Option<i64>,
    pub exclude_event_seqs: Vec<i64>,
    pub exclude_event_ids: Vec<String>,
    /// Opt-in mounted shared read-only knowledge packs (`data/knowledge/packs/<pack>/`).
    pub mounted_knowledge_packs: Vec<String>,
    /// Optional inclusive lower bound on event timestamp (`events.ts >= after_ms`).
    pub after_ms: Option<i64>,
    /// Optional inclusive upper bound on event timestamp (`events.ts <= before_ms`).
    pub before_ms: Option<i64>,
}

/// Dual-track recall query supporting primary frame terms, speaker names, conditional recent
/// context expansion (only applied when primary text is short or anaphoric), and event recency.
#[derive(Debug, Clone, Default)]
pub struct RecallQuery {
    pub primary_text: String,
    pub speaker_names: Vec<String>,
    pub recent_context: Vec<String>,
    pub reference_ts: Option<i64>,
}

/// Normalized Stage B query vector + per-profile cosine similarity floor.
#[derive(Debug, Clone)]
pub struct DenseQueryVector {
    pub model_fingerprint: String,
    pub vector: Vec<f32>,
    pub min_cosine: f32,
}

/// Pending wiki chunk queued for zero-lock background embedding.
#[derive(Debug, Clone)]
pub struct PendingWikiEmbed {
    pub scope: String,
    pub filename: String,
    pub heading: String,
    pub chunk_hash: String,
    pub embed_text: String,
}

/// Cached extracted document text stored per `(scope, sha256)` in `attachment_text_cache`
/// and atomically erased on `tombstone_recall`.
#[derive(Debug, Clone)]
pub struct CachedAttachmentText {
    pub sha256: String,
    pub file_name: String,
    pub mime_type: String,
    pub extracted_text: String,
    pub char_count: usize,
    pub truncated: bool,
}

type JargonCacheMap = HashMap<String, (i64, u64, Arc<super::jargon::ScopeJargonMatcher>)>;

const ONLINE_READ_POOL_CONNS: usize = 4;

/// Zero-Split-Brain Scoped Memory Store:
/// - SQLite owns immutable `events` + mechanical state (`room_tempo`, `actor_stance`, `worker_tasks`).
/// - Dedicated on-disk WAL read-only pool (`read_conns`) serves online read-only hot paths
///   (`load_zone3`, `recall_with_options`, fact/graph reads) without contending on the write mutex.
/// - Disk Scoped Markdown (`data/memory/`) owns distilled long-term memory.
/// - `wiki_blobs`, `wiki_snapshots`, `wiki_chunks`, `wiki_chunks_fts`, `memory_embeddings` are 100% derived read-only projections.
/// - Lock order invariant: ALWAYS acquire `disk_io_lock` BEFORE `conn` to eliminate disk/DB TOCTOU without deadlocks.
pub struct ScopedMemoryStore {
    pub(super) disk_io_lock: Mutex<()>,
    pub(super) conn: Mutex<Connection>,
    read_conns: Vec<Mutex<Connection>>,
    read_rr: AtomicUsize,
    db_path: Option<PathBuf>,
    wiki_root: PathBuf,
    pub(super) knowledge_root: PathBuf,
    pub(super) jieba: Arc<Jieba>,
    firewall: ScopeFirewall,
    mtime_cache: Mutex<HashMap<PathBuf, SystemTime>>,
    pub(super) knowledge_mtime_cache: Mutex<HashMap<PathBuf, SystemTime>>,
    pub(super) lorebook_cache: Mutex<HashMap<String, Vec<super::v2_store::LorebookEntry>>>,
    jargon_matcher_cache: Mutex<JargonCacheMap>,
    jargon_gen: AtomicU64,
    pub(super) fact_gen: AtomicU64,
    pub(super) wiki_dirty_notify: Arc<Notify>,
    /// Name stored with the bot's own messages; prompts quote them under it.
    bot_name: std::sync::RwLock<String>,
}

impl ScopedMemoryStore {
    pub(super) fn lock_conn(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_bot_name(&self, name: &str) {
        *self.bot_name.write().unwrap_or_else(|e| e.into_inner()) = name.to_string();
    }

    fn bot_name(&self) -> String {
        self.bot_name
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Applies modular per-plugin SQLite schema migrations registered in `registry`.
    pub fn apply_plugin_migrations(
        &self,
        registry: &martin_kernel::MigrationRegistry,
    ) -> Result<usize, MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        Ok(registry.apply_all(&mut conn)?)
    }

    /// Reads a scoped wiki Markdown file using a compile-time System 0 [`martin_kernel::ReadCap`] proof.
    pub fn read_wiki_with_cap(
        &self,
        cap: &martin_kernel::ReadCap,
        filename: WikiFilename,
    ) -> Result<(String, Option<String>), MemoryError> {
        self.read_disk_wiki_with_sha(cap.target_scope(), filename)
    }
}

/// Result of looking up a replied-to message locally in SQLite (recall-safe, zero network calls).
#[derive(Debug, Clone)]
pub enum ReplyLookup {
    NotFound,
    Recalled,
    Found {
        actor_id: String,
        actor_name: String,
        trust_tier: TrustTier,
        event_type: String,
        text_content: Option<String>,
        attachments: Vec<AttachmentRef>,
        forward_context: Option<Box<ForwardContext>>,
        is_forwarded: bool,
    },
}

fn parse_trust_tier(s: &str) -> TrustTier {
    match s {
        "OWNER" => TrustTier::Owner,
        "TRUSTED" => TrustTier::Trusted,
        "MEMBER" => TrustTier::Member,
        "BOT" => TrustTier::Bot,
        _ => TrustTier::Unknown,
    }
}

fn redact_attachment_for_storage(att: &AttachmentRef) -> AttachmentRef {
    let mut cloned = att.clone();
    if cloned
        .url
        .as_deref()
        .is_some_and(|u| u.trim_start().to_ascii_lowercase().starts_with("data:"))
    {
        cloned.url = Some("[inline_data_uri_redacted]".to_string());
    }
    if cloned
        .thumbnail_url
        .as_deref()
        .is_some_and(|u| u.trim_start().to_ascii_lowercase().starts_with("data:"))
    {
        cloned.thumbnail_url = Some("[inline_data_uri_redacted]".to_string());
    }
    cloned
}

pub(super) fn parse_rich_payload(
    payload_json: &str,
) -> (
    Vec<AttachmentRef>,
    Option<ReplyContext>,
    Option<ForwardContext>,
    bool,
) {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(payload_json) else {
        return (Vec::new(), None, None, false);
    };
    let attachments: Vec<AttachmentRef> = v
        .get("attachments")
        .and_then(|a| serde_json::from_value(a.clone()).ok())
        .unwrap_or_default();
    let reply_context: Option<ReplyContext> = v
        .get("reply_context")
        .filter(|r| !r.is_null())
        .and_then(|r| serde_json::from_value(r.clone()).ok());
    let forward_context: Option<ForwardContext> = v
        .get("forward_context")
        .filter(|f| !f.is_null())
        .and_then(|f| serde_json::from_value(f.clone()).ok());
    let is_forwarded = v
        .get("is_forwarded")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
        || forward_context.is_some();
    (attachments, reply_context, forward_context, is_forwarded)
}

fn is_forwarded_payload(payload_json: &str) -> bool {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(payload_json) else {
        return false;
    };
    v.get("is_forwarded")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
        || v.get("forward_context").is_some_and(|f| !f.is_null())
}

fn json_string_array_contains(json_str: &str, target: &str) -> bool {
    serde_json::from_str::<Vec<String>>(json_str)
        .map(|arr| arr.iter().any(|s| s == target))
        .unwrap_or(false)
}

fn redact_worker_tasks_for_event(
    conn: &Connection,
    scope_key: &str,
    target_event_id: &str,
    requester_only: Option<&str>,
    now_ts: i64,
) -> Result<(), rusqlite::Error> {
    let mut stmt = conn.prepare(
        "SELECT task_id, trigger_event_id, source_event_ids_json, requester_id
         FROM worker_tasks
         WHERE scope = ?1 AND (goal != '[REDACTED_BY_RECALL]' OR status IN ('QUEUED', 'SCHEDULED', 'RUNNING'))",
    )?;
    let rows: Vec<(String, String, String, String)> = stmt
        .query_map(params![scope_key], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    for (task_id, trig, sources_json, req_id) in rows {
        if let Some(req) = requester_only
            && req_id != req
        {
            continue;
        }
        if trig == target_event_id || json_string_array_contains(&sources_json, target_event_id) {
            conn.execute(
                "UPDATE worker_tasks
                 SET goal = '[REDACTED_BY_RECALL]',
                     folded_result = '[REDACTED_BY_RECALL]',
                     status = CASE WHEN status IN ('QUEUED', 'SCHEDULED', 'RUNNING') THEN 'CANCELLED' ELSE status END,
                     finished_at = COALESCE(finished_at, ?1)
                 WHERE task_id = ?2",
                params![now_ts, task_id],
            )?;
        }
    }
    Ok(())
}

fn redact_worker_folds_for_event(
    conn: &Connection,
    scope_key: &str,
    target_event_id: &str,
    now_ts: i64,
) -> Result<(), rusqlite::Error> {
    let mut stmt = conn.prepare(
        "SELECT seq, reply_to_id, payload_json
         FROM events
         WHERE scope = ?1 AND event_type = 'worker_fold' AND recalled_at IS NULL",
    )?;
    let rows: Vec<(i64, Option<String>, String)> = stmt
        .query_map(params![scope_key], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    for (seq, reply_to, payload_json) in rows {
        let matched_primary = reply_to.as_deref() == Some(target_event_id);
        let matched_source = serde_json::from_str::<serde_json::Value>(&payload_json)
            .ok()
            .and_then(|v| v.get("source_event_ids").cloned())
            .and_then(|arr| serde_json::from_value::<Vec<String>>(arr).ok())
            .is_some_and(|ids| ids.iter().any(|id| id == target_event_id));
        if matched_primary || matched_source {
            conn.execute(
                "UPDATE events
                 SET text_content = NULL, text_segmented = NULL, payload_json = '{}', recalled_at = ?1
                 WHERE seq = ?2",
                params![now_ts, seq],
            )?;
        }
    }
    Ok(())
}

/// Scrubs cached `reply_context` snippets/media from earlier quoting messages when the quoted
/// `target_event_id` is recalled, preventing recall resurrection via Zone 3 / Dreaming / gate-export quote snapshots.
/// When `requester_only` is `Some(actor_id)` (pre-startup recall where the original row is absent),
/// only quotes attributed to that `actor_id` are scrubbed so an unprivileged actor cannot blank another user's quote.
fn redact_reply_quotes_for_event(
    conn: &Connection,
    scope_key: &str,
    target_event_id: &str,
    requester_only: Option<&str>,
) -> Result<(), rusqlite::Error> {
    let mut stmt = conn.prepare(
        "SELECT seq, payload_json
         FROM events
         WHERE scope = ?1 AND event_type = 'message' AND recalled_at IS NULL
           AND reply_to_id = ?2 AND payload_json != '{}' AND payload_json != ''",
    )?;
    let rows: Vec<(i64, String)> = stmt
        .query_map(params![scope_key, target_event_id], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    for (seq, payload_json) in rows {
        if let Ok(mut v) = serde_json::from_str::<serde_json::Value>(&payload_json)
            && let Some(obj) = v.as_object_mut()
            && let Some(rc_val) = obj.get("reply_context")
            && !rc_val.is_null()
        {
            if let Some(req_actor) = requester_only {
                let quoted_author = rc_val.get("author_id").and_then(|a| a.as_str());
                if quoted_author != Some(req_actor) {
                    continue;
                }
            }
            let scrubbed = ReplyContext {
                target_event_id: target_event_id.to_string(),
                unavailable_or_recalled: true,
                ..Default::default()
            };
            if let Ok(val) = serde_json::to_value(scrubbed) {
                obj.insert("reply_context".to_string(), val);
                if let Ok(new_json) = serde_json::to_string(&v) {
                    conn.execute(
                        "UPDATE events SET payload_json = ?1 WHERE seq = ?2",
                        params![new_json, seq],
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// Scrubs/tombstones `event_type = 'edit'` audit rows whose `payload_json.target_event_id` matches
/// the recalled `target_event_id`, preventing edited plaintext from surviving a later Recall.
fn redact_edit_events_for_event(
    conn: &Connection,
    scope_key: &str,
    target_event_id: &str,
    requester_only: Option<&str>,
    now_ts: i64,
) -> Result<(), rusqlite::Error> {
    let mut stmt = conn.prepare(
        "SELECT seq, actor_id, payload_json
         FROM events
         WHERE scope = ?1 AND event_type = 'edit' AND recalled_at IS NULL",
    )?;
    let rows: Vec<(i64, String, String)> = stmt
        .query_map(params![scope_key], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    for (seq, actor_id, payload_json) in rows {
        if let Some(req_actor) = requester_only
            && actor_id != req_actor
        {
            continue;
        }
        let matched = serde_json::from_str::<serde_json::Value>(&payload_json)
            .ok()
            .and_then(|v| {
                v.get("target_event_id")
                    .and_then(|t| t.as_str())
                    .map(|t| t == target_event_id)
            })
            .unwrap_or(false);
        if matched {
            conn.execute(
                "UPDATE events
                 SET text_content = NULL, text_segmented = NULL, payload_json = '{}', recalled_at = ?1
                 WHERE seq = ?2",
                params![now_ts, seq],
            )?;
        }
    }
    Ok(())
}

/// Refreshes cached `reply_context.snippet` (and clears stale partial `quote_text`) on earlier
/// quoting messages after `target_event_id` is edited in place, preventing pre-edit text from lingering.
fn refresh_reply_quotes_after_edit(
    conn: &Connection,
    scope_key: &str,
    target_event_id: &str,
    new_text: &str,
) -> Result<(), rusqlite::Error> {
    let mut stmt = conn.prepare(
        "SELECT seq, payload_json
         FROM events
         WHERE scope = ?1 AND event_type = 'message' AND recalled_at IS NULL
           AND reply_to_id = ?2 AND payload_json != '{}' AND payload_json != ''",
    )?;
    let rows: Vec<(i64, String)> = stmt
        .query_map(params![scope_key, target_event_id], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    let new_snip = crate::harness::firewall::compact_snippet(new_text, 240);
    for (seq, payload_json) in rows {
        if let Ok(mut v) = serde_json::from_str::<serde_json::Value>(&payload_json)
            && let Some(obj) = v.as_object_mut()
            && let Some(rc_val) = obj.get("reply_context")
            && !rc_val.is_null()
            && let Ok(mut rc) = serde_json::from_value::<ReplyContext>(rc_val.clone())
            && !rc.unavailable_or_recalled
        {
            rc.snippet = Some(new_snip.clone());
            rc.quote_text = None;
            if let Ok(val) = serde_json::to_value(rc) {
                obj.insert("reply_context".to_string(), val);
                if let Ok(new_json) = serde_json::to_string(&v) {
                    conn.execute(
                        "UPDATE events SET payload_json = ?1 WHERE seq = ?2",
                        params![new_json, seq],
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn parse_trust_tier_db(raw: &str) -> TrustTier {
    match raw {
        "OWNER" => TrustTier::Owner,
        "TRUSTED" => TrustTier::Trusted,
        "MEMBER" => TrustTier::Member,
        "BOT" => TrustTier::Bot,
        _ => TrustTier::Unknown,
    }
}

fn can_manage_reminder(
    requester_id: &str,
    requester_tier: TrustTier,
    owner_id: &str,
    owner_tier: TrustTier,
) -> bool {
    requester_id == owner_id
        || (requester_tier >= TrustTier::Trusted && requester_tier >= owner_tier)
}

fn verify_sources_not_recalled_in_tx(
    tx: &rusqlite::Transaction<'_>,
    scope_key: &str,
    all_sources: &[String],
) -> Result<(), MemoryError> {
    for eid in all_sources {
        let is_recalled: Option<Option<i64>> = tx
            .query_row(
                "SELECT recalled_at FROM events WHERE scope = ?1 AND event_id = ?2",
                params![scope_key, eid],
                |r| r.get(0),
            )
            .optional()?;
        if is_recalled.flatten().is_some() {
            return Err(MemoryError::PolicyViolation(
                "source event was recalled".to_string(),
            ));
        }
        let has_tombstone: Option<i64> = tx
            .query_row(
                "SELECT recalled_at FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2 LIMIT 1",
                params![scope_key, eid],
                |r| r.get(0),
            )
            .optional()?;
        if has_tombstone.is_some() {
            return Err(MemoryError::PolicyViolation(
                "source event has pre-recall tombstone".to_string(),
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct DueReminder {
    pub task_id: String,
    pub short_id: String,
    pub scope: ActiveScope,
    pub channel_id: String,
    pub requester_id: String,
    pub effective_tier: crate::core::types::TrustTier,
    pub goal: String,
    pub schedule_kind: String,
    pub cron_expr: Option<String>,
    pub tz_spec: String,
    pub run_at: i64,
    pub mention_targets: Vec<MentionTarget>,
    pub fire_count: u32,
    pub max_fires: u32,
    pub expires_at: Option<i64>,
    pub consecutive_failures: u32,
}

#[derive(Debug, Clone)]
pub struct ScheduledReminderRow {
    pub task_id: String,
    pub short_id: String,
    pub requester_id: String,
    pub effective_tier: TrustTier,
    pub goal: String,
    pub schedule_kind: String,
    pub cron_expr: Option<String>,
    pub tz_spec: String,
    pub run_at: i64,
    pub fire_count: u32,
    pub max_fires: u32,
    pub expires_at: Option<i64>,
    pub mention_targets: Vec<MentionTarget>,
}

#[derive(Debug, Clone)]
pub struct ReminderScheduleSpec {
    pub task_id: String,
    pub short_id: String,
    pub scope: ActiveScope,
    pub channel_id: String,
    pub trigger_event_id: String,
    pub source_event_ids: Vec<String>,
    pub requester_id: String,
    pub effective_tier: TrustTier,
    pub goal: String,
    pub schedule_kind: String,
    pub cron_expr: Option<String>,
    pub tz_spec: String,
    pub run_at: i64,
    pub max_fires: u32,
    pub expires_at: Option<i64>,
    pub mention_targets: Vec<MentionTarget>,
    pub created_at: i64,
    pub max_per_scope: usize,
    pub max_per_actor: usize,
    pub max_cron_per_scope: usize,
    pub max_cron_per_actor: usize,
}

#[derive(Debug, Clone)]
pub struct ReminderUpdateSpec {
    pub scope: ActiveScope,
    pub reminder_id: String,
    pub requester_id: String,
    pub requester_tier: TrustTier,
    pub trigger_event_id: String,
    pub source_event_ids: Vec<String>,
    pub new_goal: Option<String>,
    /// Optional one-shot delay in seconds (`Some(delay)` switches/keeps `schedule_kind = "once"`).
    pub new_delay_secs: Option<i64>,
    /// Optional 5-field cron expression (`Some(expr)` switches/keeps `schedule_kind = "cron"`).
    pub new_cron_expr: Option<String>,
    /// Optional timezone override (validated IANA TZ or `UTC±HH:MM`).
    pub new_tz_spec: Option<String>,
    pub new_max_fires: Option<u32>,
    pub now_ts: i64,
    pub min_cron_interval_secs: u64,
    pub default_cron_max_fires: u32,
    pub max_horizon_days: u32,
    pub max_cron_per_scope: usize,
    pub max_cron_per_actor: usize,
}

/// Upgrades legacy V1 `memory_embeddings` and `sticker_bank` tables BEFORE executing `SCHEMA_SQL`,
/// because `SCHEMA_SQL` creates indexes and FTS5 triggers referencing V2 columns (`sha256`,
/// `status`, `platform_unique_id`, `sticker_id`) that do not exist on legacy V1 tables.
/// Returns `true` if `sticker_bank` was rebuilt and requires a post-schema `sticker_bank_fts` backfill.
fn prepare_legacy_tables_before_schema(conn: &mut Connection) -> Result<bool, MemoryError> {
    // 0. Ensure legacy `wiki_chunks` tables have `chunk_hash` & `section_prior` BEFORE `SCHEMA_SQL`
    //    creates `idx_wiki_chunks_scope_hash ON wiki_chunks(scope, chunk_hash)`.
    let has_wiki_chunks: i64 = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'wiki_chunks')",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    if has_wiki_chunks != 0 {
        let cols: Vec<String> = {
            let mut stmt = conn.prepare("PRAGMA table_info(wiki_chunks)")?;
            stmt.query_map([], |r| r.get(1))?
                .collect::<Result<Vec<_>, _>>()?
        };
        if !cols.iter().any(|c| c == "chunk_hash") {
            conn.execute(
                "ALTER TABLE wiki_chunks ADD COLUMN chunk_hash TEXT NOT NULL DEFAULT ''",
                [],
            )?;
        }
        if !cols.iter().any(|c| c == "section_prior") {
            conn.execute(
                "ALTER TABLE wiki_chunks ADD COLUMN section_prior REAL NOT NULL DEFAULT 1.0",
                [],
            )?;
        }
    }

    // 0b. Ensure legacy pre-V3 `worker_tasks` tables have `short_id` BEFORE `SCHEMA_SQL`
    //     creates `idx_worker_scope_short_id ON worker_tasks(scope, short_id)`.
    let has_worker_tasks: i64 = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'worker_tasks')",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    if has_worker_tasks != 0 {
        let cols: Vec<String> = {
            let mut stmt = conn.prepare("PRAGMA table_info(worker_tasks)")?;
            stmt.query_map([], |r| r.get(1))?
                .collect::<Result<Vec<_>, _>>()?
        };
        if !cols.iter().any(|c| c == "short_id") {
            conn.execute(
                "ALTER TABLE worker_tasks ADD COLUMN short_id TEXT NOT NULL DEFAULT ''",
                [],
            )?;
        }
    }

    let mem_emb_sql: Option<String> = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'memory_embeddings'",
            [],
            |r| r.get(0),
        )
        .optional()?;
    if let Some(ddl) = mem_emb_sql
        && (!ddl.contains("'mcp_tool'")
            || !ddl.contains("'sticker'")
            || !ddl.contains("'knowledge'")
            || !ddl.contains("'fact'"))
    {
        let tx = conn.transaction()?;
        tx.execute_batch(
            "ALTER TABLE memory_embeddings RENAME TO _memory_embeddings_v1_legacy;
             CREATE TABLE memory_embeddings (
               scope             TEXT NOT NULL,
               source_kind       TEXT NOT NULL CHECK (source_kind IN ('wiki', 'event', 'sticker', 'mcp_tool', 'knowledge', 'fact')),
               source_key        TEXT NOT NULL,
               source_sha256     TEXT NOT NULL,
               model_fingerprint TEXT NOT NULL,
               dims              INTEGER NOT NULL CHECK (dims BETWEEN 64 AND 1536),
               vec_i8            BLOB NOT NULL,
               updated_at        INTEGER NOT NULL,
               PRIMARY KEY (scope, source_kind, source_key)
             );
             INSERT INTO memory_embeddings
               (scope, source_kind, source_key, source_sha256, model_fingerprint, dims, vec_i8, updated_at)
             SELECT scope, source_kind, source_key, source_sha256, model_fingerprint, dims, vec_i8, updated_at
             FROM _memory_embeddings_v1_legacy;
             DROP TABLE _memory_embeddings_v1_legacy;",
        )?;
        tx.commit()?;
    }

    let sticker_sql: Option<String> = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'sticker_bank'",
            [],
            |r| r.get(0),
        )
        .optional()?;
    let needs_sticker_rebuild = sticker_sql
        .as_deref()
        .is_some_and(|ddl| !ddl.contains("sticker_id") || !ddl.contains("pack/%"));
    if needs_sticker_rebuild {
        let tx = conn.transaction()?;
        tx.execute_batch(
            "DROP TRIGGER IF EXISTS trg_sticker_ai;
             DROP TRIGGER IF EXISTS trg_sticker_bu;
             DROP TRIGGER IF EXISTS trg_sticker_au;
             DROP TRIGGER IF EXISTS trg_sticker_bd;
             DROP TABLE IF EXISTS sticker_bank_fts;
             ALTER TABLE sticker_bank RENAME TO _sticker_bank_v0_legacy;
             CREATE TABLE sticker_bank (
               sticker_id             INTEGER PRIMARY KEY AUTOINCREMENT,
               scope                  TEXT NOT NULL CHECK (
                                        scope LIKE 'group/%/%' OR scope LIKE 'pack/%'
                                      ),
               phash                  TEXT NOT NULL,
               sha256                 TEXT NOT NULL,
               status                 TEXT NOT NULL DEFAULT 'CANDIDATE'
                                        CHECK (status IN ('CANDIDATE', 'ACTIVE', 'REJECTED')),
               reject_reason          TEXT,
               file_path              TEXT NOT NULL DEFAULT '',
               platform_ref           TEXT,
               platform_unique_id     TEXT,
               media_kind             TEXT NOT NULL DEFAULT 'sticker'
                                        CHECK (media_kind IN ('sticker', 'animation', 'photo')),
               mime_type              TEXT NOT NULL DEFAULT 'image/webp',
               is_animated            INTEGER NOT NULL DEFAULT 0,
               visual_desc            TEXT,
               ocr_text               TEXT,
               vibe_tags_seg          TEXT NOT NULL DEFAULT '',
               usage_example          TEXT,
               emotion_fit_json       TEXT NOT NULL DEFAULT '[\"playful\",\"neutral\"]',
               forbidden_tempos_json  TEXT NOT NULL DEFAULT '[\"somber\"]',
               seen_count             INTEGER NOT NULL DEFAULT 1,
               distinct_senders       INTEGER NOT NULL DEFAULT 1,
               sent_count             INTEGER NOT NULL DEFAULT 0,
               feedback_score         REAL NOT NULL DEFAULT 0.0,
               pinned                 INTEGER NOT NULL DEFAULT 0,
               created_at             INTEGER NOT NULL,
               last_seen_at           INTEGER NOT NULL,
               last_sent_at           INTEGER NOT NULL DEFAULT 0,
               UNIQUE (scope, phash)
             );
             INSERT INTO sticker_bank (
               scope, phash, sha256, status, file_path, visual_desc, vibe_tags_seg,
               usage_example, seen_count, distinct_senders, sent_count, created_at, last_seen_at
             )
             SELECT
               scope, phash, phash, 'ACTIVE', file_path, visual_desc, vibe_tags_seg,
               usage_example, seen_count, 1, sent_count, last_seen_at, last_seen_at
             FROM _sticker_bank_v0_legacy;
             DROP TABLE _sticker_bank_v0_legacy;",
        )?;
        tx.commit()?;
    }

    Ok(needs_sticker_rebuild)
}

fn ensure_schema_migrations(
    conn: &mut Connection,
    migrated_sticker_bank: bool,
) -> Result<(), MemoryError> {
    // 1. Add `worker_tasks.channel_id` and `source_event_ids_json` if upgrading from V0/V0.5/V1
    {
        let mut stmt = conn.prepare("PRAGMA table_info(worker_tasks)")?;
        let cols: Vec<String> = stmt
            .query_map([], |r| r.get(1))?
            .collect::<Result<Vec<_>, _>>()?;
        if !cols.iter().any(|c| c == "channel_id") {
            conn.execute(
                "ALTER TABLE worker_tasks ADD COLUMN channel_id TEXT NOT NULL DEFAULT ''",
                [],
            )?;
        }
        if !cols.iter().any(|c| c == "source_event_ids_json") {
            conn.execute(
                "ALTER TABLE worker_tasks ADD COLUMN source_event_ids_json TEXT NOT NULL DEFAULT '[]'",
                [],
            )?;
        }
        // RFC-0004 Pillar 1: recurring cron & structured mention columns on `worker_tasks`
        let v3_worker_cols: &[(&str, &str)] = &[
            ("short_id", "TEXT NOT NULL DEFAULT ''"),
            (
                "schedule_kind",
                "TEXT NOT NULL DEFAULT 'once' CHECK (schedule_kind IN ('once','cron'))",
            ),
            ("cron_expr", "TEXT"),
            ("tz_spec", "TEXT NOT NULL DEFAULT 'UTC+00:00'"),
            ("mention_targets_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("fire_count", "INTEGER NOT NULL DEFAULT 0"),
            ("max_fires", "INTEGER NOT NULL DEFAULT 1"),
            ("expires_at", "INTEGER"),
            ("last_fired_at", "INTEGER"),
            ("consecutive_failures", "INTEGER NOT NULL DEFAULT 0"),
        ];
        for (col_name, col_def) in v3_worker_cols {
            if !cols.iter().any(|c| c == col_name) {
                conn.execute(
                    &format!("ALTER TABLE worker_tasks ADD COLUMN {col_name} {col_def}"),
                    [],
                )?;
            }
        }
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_worker_scope_short_id
             ON worker_tasks(scope, short_id) WHERE status = 'SCHEDULED'",
            [],
        )?;
        // Backfill `short_id` on pre-V3 migrated reminder rows so `cancel_reminder`/`update_reminder`
        // can locate them by their listed short ID immediately after upgrade.
        let legacy_short_ids: Vec<String> = {
            let mut s = conn.prepare(
                "SELECT task_id FROM worker_tasks WHERE run_at IS NOT NULL AND short_id = ''",
            )?;
            s.query_map([], |r| r.get(0))?
                .collect::<Result<Vec<_>, _>>()?
        };
        for tid in legacy_short_ids {
            let sid = crate::skills::cron::derive_reminder_short_id(&tid);
            conn.execute(
                "UPDATE worker_tasks SET short_id = ?1 WHERE task_id = ?2 AND short_id = ''",
                params![sid, tid],
            )?;
        }
    }

    // 2. Ensure `recall_tombstones` table exists on upgraded DBs
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS recall_tombstones (
           scope          TEXT NOT NULL,
           event_id       TEXT NOT NULL,
           requester_id   TEXT NOT NULL,
           requester_tier TEXT NOT NULL CHECK (requester_tier IN ('OWNER','TRUSTED','MEMBER','UNKNOWN','BOT')),
           recalled_at    INTEGER NOT NULL,
           PRIMARY KEY (scope, event_id, requester_id)
         );",
    )?;

    // 3. Migrate legacy global `UNIQUE(event_id)` on `events` -> per-scope `UNIQUE(scope, event_id)`
    //    so Telegram/platform per-chat sequential `message_id`s never collide across scopes!
    let mut has_legacy_global_unique = false;
    {
        let mut idx_stmt = conn.prepare("PRAGMA index_list(events)")?;
        let unique_indexes: Vec<String> = idx_stmt
            .query_map([], |r| Ok((r.get::<_, String>(1)?, r.get::<_, i64>(2)?)))?
            .filter_map(Result::ok)
            .filter(|(_, is_unique)| *is_unique == 1)
            .map(|(name, _)| name)
            .collect();
        for idx_name in unique_indexes {
            let escaped = idx_name.replace('"', "\"\"");
            let mut info_stmt = conn.prepare(&format!("PRAGMA index_info(\"{escaped}\")"))?;
            let cols: Vec<String> = info_stmt
                .query_map([], |r| r.get(2))?
                .collect::<Result<Vec<_>, _>>()?;
            if cols.len() == 1 && cols[0] == "event_id" {
                has_legacy_global_unique = true;
                break;
            }
        }
    }

    if has_legacy_global_unique {
        let tx = conn.transaction()?;
        tx.execute_batch(
            "DROP TRIGGER IF EXISTS trg_events_ai;
             DROP TRIGGER IF EXISTS trg_events_bu;
             DROP TRIGGER IF EXISTS trg_events_au;
             DROP TRIGGER IF EXISTS trg_events_bd;
             DROP TABLE IF EXISTS events_fts;
             ALTER TABLE events RENAME TO _events_v0_legacy;
             CREATE TABLE events (
               seq            INTEGER PRIMARY KEY AUTOINCREMENT,
               event_id       TEXT NOT NULL,
               ts             INTEGER NOT NULL,
               platform       TEXT NOT NULL,
               scope          TEXT NOT NULL CHECK (
                                scope = 'self'
                                OR scope LIKE 'group/%/%'
                                OR scope LIKE 'private/%/%'
                              ),
               channel_id     TEXT NOT NULL,
               actor_id       TEXT NOT NULL,
               actor_name     TEXT,
               trust_tier     TEXT NOT NULL CHECK (trust_tier IN ('OWNER','TRUSTED','MEMBER','UNKNOWN','BOT')),
               event_type     TEXT NOT NULL,
               reply_to_id    TEXT,
               text_content   TEXT,
               text_segmented TEXT,
               payload_json   TEXT NOT NULL DEFAULT '{}',
               salience       REAL NOT NULL DEFAULT 0.1,
               recalled_at    INTEGER,
               UNIQUE(scope, event_id)
             );
             INSERT INTO events (seq, event_id, ts, platform, scope, channel_id, actor_id, actor_name, trust_tier, event_type, reply_to_id, text_content, text_segmented, payload_json, salience, recalled_at)
             SELECT seq, event_id, ts, platform, scope, channel_id, actor_id, actor_name, trust_tier, event_type, reply_to_id, text_content, text_segmented, payload_json, salience, recalled_at
             FROM _events_v0_legacy;
             DROP TABLE _events_v0_legacy;
             CREATE INDEX IF NOT EXISTS idx_events_scope_seq      ON events(scope, seq);
             CREATE INDEX IF NOT EXISTS idx_events_scope_ts       ON events(scope, ts);
             CREATE INDEX IF NOT EXISTS idx_events_scope_salience ON events(scope, salience, seq) WHERE recalled_at IS NULL;
             CREATE INDEX IF NOT EXISTS idx_events_actor_ts       ON events(actor_id, ts);
             CREATE VIRTUAL TABLE events_fts USING fts5(
               text_segmented,
               scope UNINDEXED,
               content='events',
               content_rowid='seq',
               tokenize='unicode61'
             );
             INSERT INTO events_fts(rowid, text_segmented, scope)
             SELECT seq, text_segmented, scope
             FROM events
             WHERE event_type = 'message'
               AND recalled_at IS NULL
               AND text_segmented IS NOT NULL
               AND text_segmented != '';
             CREATE TRIGGER trg_events_ai AFTER INSERT ON events
             WHEN NEW.event_type = 'message'
               AND NEW.recalled_at IS NULL
               AND NEW.text_segmented IS NOT NULL
               AND NEW.text_segmented != ''
             BEGIN
               INSERT INTO events_fts(rowid, text_segmented, scope)
               VALUES (NEW.seq, NEW.text_segmented, NEW.scope);
             END;
             CREATE TRIGGER trg_events_bu BEFORE UPDATE OF text_segmented, recalled_at ON events
             WHEN OLD.event_type = 'message'
               AND OLD.recalled_at IS NULL
               AND OLD.text_segmented IS NOT NULL
               AND OLD.text_segmented != ''
             BEGIN
               INSERT INTO events_fts(events_fts, rowid, text_segmented, scope)
               VALUES ('delete', OLD.seq, OLD.text_segmented, OLD.scope);
             END;
             CREATE TRIGGER trg_events_au AFTER UPDATE OF text_segmented, recalled_at ON events
             WHEN NEW.event_type = 'message'
               AND NEW.recalled_at IS NULL
               AND NEW.text_segmented IS NOT NULL
               AND NEW.text_segmented != ''
             BEGIN
               INSERT INTO events_fts(rowid, text_segmented, scope)
               VALUES (NEW.seq, NEW.text_segmented, NEW.scope);
             END;
             CREATE TRIGGER trg_events_bd BEFORE DELETE ON events
             WHEN OLD.event_type = 'message'
               AND OLD.recalled_at IS NULL
               AND OLD.text_segmented IS NOT NULL
               AND OLD.text_segmented != ''
             BEGIN
               INSERT INTO events_fts(events_fts, rowid, text_segmented, scope)
               VALUES ('delete', OLD.seq, OLD.text_segmented, OLD.scope);
             END;",
        )?;
        tx.commit()?;
    }

    // 4. Add `wiki_chunks.chunk_hash` / `section_prior` and derived `memory_embeddings` table on upgraded DBs.
    {
        let mut stmt = conn.prepare("PRAGMA table_info(wiki_chunks)")?;
        let cols: Vec<String> = stmt
            .query_map([], |r| r.get(1))?
            .collect::<Result<Vec<_>, _>>()?;
        if !cols.iter().any(|c| c == "chunk_hash") {
            conn.execute(
                "ALTER TABLE wiki_chunks ADD COLUMN chunk_hash TEXT NOT NULL DEFAULT ''",
                [],
            )?;
        }
        if !cols.iter().any(|c| c == "section_prior") {
            conn.execute(
                "ALTER TABLE wiki_chunks ADD COLUMN section_prior REAL NOT NULL DEFAULT 1.0",
                [],
            )?;
        }
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_wiki_chunks_scope_hash ON wiki_chunks(scope, chunk_hash)",
            [],
        )?;
    }

    // 5. Ensure `mcp_tool_pins` has sanitized metadata columns on existing V2 DBs.
    {
        let mut stmt = conn.prepare("PRAGMA table_info(mcp_tool_pins)")?;
        let cols: Vec<String> = stmt
            .query_map([], |r| r.get(1))?
            .collect::<Result<Vec<_>, _>>()?;
        if !cols.iter().any(|c| c == "description") {
            conn.execute(
                "ALTER TABLE mcp_tool_pins ADD COLUMN description TEXT NOT NULL DEFAULT ''",
                [],
            )?;
        }
        if !cols.iter().any(|c| c == "input_schema_json") {
            conn.execute(
                "ALTER TABLE mcp_tool_pins ADD COLUMN input_schema_json TEXT NOT NULL DEFAULT '{\"type\":\"object\",\"properties\":{}}'",
                [],
            )?;
        }
        if !cols.iter().any(|c| c == "destructive_hint") {
            conn.execute(
                "ALTER TABLE mcp_tool_pins ADD COLUMN destructive_hint INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
    }

    // 6. Backfill `sticker_bank_fts` if `prepare_legacy_tables_before_schema` rebuilt a V1 `sticker_bank`.
    if migrated_sticker_bank {
        conn.execute(
            "INSERT INTO sticker_bank_fts(rowid, vibe_tags_seg, scope, phash)
             SELECT sticker_id, vibe_tags_seg, scope, phash
             FROM sticker_bank
             WHERE status = 'ACTIVE' AND vibe_tags_seg != ''",
            [],
        )?;
    }

    // 7. Add `dream_cursors.consecutive_rejections` / `last_rejected_watermark` for repeated guardrail recovery.
    {
        let mut stmt = conn.prepare("PRAGMA table_info(dream_cursors)")?;
        let cols: Vec<String> = stmt
            .query_map([], |r| r.get(1))?
            .collect::<Result<Vec<_>, _>>()?;
        if !cols.iter().any(|c| c == "consecutive_rejections") {
            conn.execute(
                "ALTER TABLE dream_cursors ADD COLUMN consecutive_rejections INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
        if !cols.iter().any(|c| c == "last_rejected_watermark") {
            conn.execute(
                "ALTER TABLE dream_cursors ADD COLUMN last_rejected_watermark INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
        if !cols.iter().any(|c| c == "last_self_claims_seq") {
            conn.execute(
                "ALTER TABLE dream_cursors ADD COLUMN last_self_claims_seq INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
            conn.execute(
                "UPDATE dream_cursors SET last_self_claims_seq = last_dreamed_seq WHERE last_dreamed_seq > 0",
                [],
            )?;
        }
        if !cols.iter().any(|c| c == "last_plans_seq") {
            conn.execute(
                "ALTER TABLE dream_cursors ADD COLUMN last_plans_seq INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
            conn.execute(
                "UPDATE dream_cursors SET last_plans_seq = last_dreamed_seq WHERE last_dreamed_seq > 0",
                [],
            )?;
        }
    }

    // 7b. Add `gate_decisions.posture`; older rows were all made without one.
    {
        let mut stmt = conn.prepare("PRAGMA table_info(gate_decisions)")?;
        let cols: Vec<String> = stmt
            .query_map([], |r| r.get(1))?
            .collect::<Result<Vec<_>, _>>()?;
        if !cols.iter().any(|c| c == "posture") {
            conn.execute(
                "ALTER TABLE gate_decisions ADD COLUMN posture TEXT NOT NULL DEFAULT 'balanced'",
                [],
            )?;
        }
    }

    // 8. Upgrade pre-Phase-4 `memory_facts` CHECK constraint to permit `'owner/canonical'` scope.
    {
        let ddl: Option<String> = conn
            .query_row(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'memory_facts'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(sql) = ddl
            && !sql.contains("owner/canonical")
        {
            conn.execute_batch(
                "PRAGMA foreign_keys = OFF;
                 BEGIN TRANSACTION;
                 CREATE TABLE memory_facts_v4 (
                   fact_id          TEXT PRIMARY KEY,
                   scope            TEXT NOT NULL CHECK (
                                      scope = 'self'
                                      OR scope = 'owner/canonical'
                                      OR scope LIKE 'group/%/%'
                                      OR scope LIKE 'private/%/%'
                                    ),
                   subject_entity   TEXT NOT NULL,
                   predicate        TEXT NOT NULL,
                   object_entity    TEXT,
                   object_value     TEXT NOT NULL,
                   cardinality      TEXT NOT NULL DEFAULT 'single' CHECK (cardinality IN ('single', 'multi')),
                   status           TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'SUPERSEDED', 'CONTESTED', 'REVOKED')),
                   valid_from_ms    INTEGER NOT NULL,
                   valid_to_ms      INTEGER,
                   ingested_at_ms   INTEGER NOT NULL,
                   superseded_by    TEXT REFERENCES memory_facts_v4(fact_id) ON DELETE SET NULL,
                   confidence       REAL NOT NULL DEFAULT 0.7,
                   origin_tier      TEXT NOT NULL CHECK (origin_tier IN ('OWNER', 'TRUSTED', 'MEMBER', 'UNKNOWN', 'BOT')),
                   is_pinned        INTEGER NOT NULL DEFAULT 0,
                   updated_at       INTEGER NOT NULL
                 );
                 INSERT INTO memory_facts_v4 SELECT * FROM memory_facts;
                 DROP TABLE memory_facts;
                 ALTER TABLE memory_facts_v4 RENAME TO memory_facts;
                 CREATE INDEX IF NOT EXISTS idx_facts_scope_active
                   ON memory_facts(scope, status, subject_entity, predicate);
                 CREATE INDEX IF NOT EXISTS idx_facts_scope_obj
                   ON memory_facts(scope, status, object_entity) WHERE object_entity IS NOT NULL;
                 CREATE INDEX IF NOT EXISTS idx_facts_scope_valid
                   ON memory_facts(scope, valid_from_ms, valid_to_ms);
                 COMMIT;
                 PRAGMA foreign_keys = ON;",
            )?;
        }
    }
    // 9. Permit `ProactiveFollowup` in the `wakeup_jobs.kind` CHECK constraint.
    {
        let ddl: Option<String> = conn
            .query_row(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'wakeup_jobs'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(old) = ddl
            && !old.contains("'ProactiveFollowup'")
        {
            // Reuse the existing definition, so the copy has the same columns in the same order.
            let new = old
                .replacen(
                    "'ProactiveCheckin'",
                    "'ProactiveCheckin', 'ProactiveFollowup'",
                    1,
                )
                .replacen("wakeup_jobs", "wakeup_jobs_v2", 1);
            conn.execute_batch(&format!(
                "BEGIN;
                 {new};
                 INSERT INTO wakeup_jobs_v2 SELECT * FROM wakeup_jobs;
                 DROP TABLE wakeup_jobs;
                 ALTER TABLE wakeup_jobs_v2 RENAME TO wakeup_jobs;
                 CREATE INDEX IF NOT EXISTS idx_wakeup_due
                   ON wakeup_jobs(status, run_at) WHERE status = 'SCHEDULED';
                 CREATE INDEX IF NOT EXISTS idx_wakeup_scope_kind
                   ON wakeup_jobs(scope, kind, status, created_at DESC);
                 COMMIT;"
            ))?;
        }
    }
    Ok(())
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
        let db_buf = db_path.as_ref().to_path_buf();
        let mut conn = Connection::open(&db_buf)?;
        let migrated_sticker_bank = prepare_legacy_tables_before_schema(&mut conn)?;
        conn.execute_batch(SCHEMA_SQL)?;
        ensure_schema_migrations(&mut conn, migrated_sticker_bank)?;
        let wiki_buf = wiki_root.as_ref().to_path_buf();
        let knowledge_root = default_knowledge_root_for(&wiki_buf);
        let mut read_conns = Vec::with_capacity(ONLINE_READ_POOL_CONNS);
        let ro_flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        for _ in 0..ONLINE_READ_POOL_CONNS {
            if let Ok(ro) = Connection::open_with_flags(&db_buf, ro_flags)
                && ro
                    .execute_batch("PRAGMA query_only = ON; PRAGMA busy_timeout = 1500;")
                    .is_ok()
            {
                read_conns.push(Mutex::new(ro));
            }
        }
        let store = Self {
            disk_io_lock: Mutex::new(()),
            conn: Mutex::new(conn),
            read_conns,
            read_rr: AtomicUsize::new(0),
            db_path: Some(db_buf),
            wiki_root: wiki_buf,
            knowledge_root,
            jieba: shared_jieba(),
            firewall,
            mtime_cache: Mutex::new(HashMap::new()),
            knowledge_mtime_cache: Mutex::new(HashMap::new()),
            lorebook_cache: Mutex::new(HashMap::new()),
            jargon_matcher_cache: Mutex::new(HashMap::new()),
            jargon_gen: AtomicU64::new(0),
            fact_gen: AtomicU64::new(0),
            wiki_dirty_notify: Arc::new(Notify::new()),
            bot_name: std::sync::RwLock::new(crate::persona::PersonaIdentity::default().name),
        };
        let _ = store.rebuild_legacy_wiki_chunks_if_needed();
        let _ = store.backfill_mcp_tools_fts_if_empty();
        let _ = store.sync_disk_wiki(&MemoryScope::SelfPublic);
        Ok(store)
    }

    pub fn open_in_memory(
        wiki_root: impl AsRef<Path>,
        firewall: ScopeFirewall,
    ) -> Result<Self, MemoryError> {
        fs::create_dir_all(wiki_root.as_ref())?;
        let mut conn = Connection::open_in_memory()?;
        let migrated_sticker_bank = prepare_legacy_tables_before_schema(&mut conn)?;
        conn.execute_batch(SCHEMA_SQL)?;
        ensure_schema_migrations(&mut conn, migrated_sticker_bank)?;
        let wiki_buf = wiki_root.as_ref().to_path_buf();
        let knowledge_root = default_knowledge_root_for(&wiki_buf);
        let store = Self {
            disk_io_lock: Mutex::new(()),
            conn: Mutex::new(conn),
            read_conns: Vec::new(),
            read_rr: AtomicUsize::new(0),
            db_path: None,
            wiki_root: wiki_buf,
            knowledge_root,
            jieba: shared_jieba(),
            firewall,
            mtime_cache: Mutex::new(HashMap::new()),
            knowledge_mtime_cache: Mutex::new(HashMap::new()),
            lorebook_cache: Mutex::new(HashMap::new()),
            jargon_matcher_cache: Mutex::new(HashMap::new()),
            jargon_gen: AtomicU64::new(0),
            fact_gen: AtomicU64::new(0),
            wiki_dirty_notify: Arc::new(Notify::new()),
            bot_name: std::sync::RwLock::new(crate::persona::PersonaIdentity::default().name),
        };
        let _ = store.rebuild_legacy_wiki_chunks_if_needed();
        let _ = store.backfill_mcp_tools_fts_if_empty();
        let _ = store.sync_disk_wiki(&MemoryScope::SelfPublic);
        Ok(store)
    }

    /// Overrides the default read-only custom knowledge root (`<wiki_root>/../knowledge`).
    pub fn with_knowledge_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.knowledge_root = root.into();
        self
    }

    pub fn knowledge_root(&self) -> &Path {
        &self.knowledge_root
    }

    /// Underlying on-disk SQLite path (`None` for ephemeral in-memory test stores).
    pub fn db_path(&self) -> Option<&Path> {
        self.db_path.as_deref()
    }

    /// Returns `true` when `scope` is a configured Owner `private/*` DM authorized for `owner/canonical`.
    pub fn is_verified_owner_private_scope(&self, scope: &ActiveScope) -> bool {
        self.firewall.is_verified_owner_private_scope(scope)
    }

    /// Returns `true` when dedicated WAL read-only connections are active for online reads.
    pub fn has_online_read_pool(&self) -> bool {
        !self.read_conns.is_empty()
    }

    /// Executes a read-only SQLite query against the round-robin WAL read-only pool (on disk)
    /// or falls back cleanly to the primary connection (for ephemeral `:memory:` stores).
    pub(crate) fn with_read_conn<T>(
        &self,
        f: impl FnOnce(&Connection) -> Result<T, MemoryError>,
    ) -> Result<T, MemoryError> {
        if self.read_conns.is_empty() {
            let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            f(&conn)
        } else {
            let idx = self.read_rr.fetch_add(1, Ordering::Relaxed) % self.read_conns.len();
            let conn = self.read_conns[idx]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            f(&conn)
        }
    }

    /// Fallback helper for [`super::read_pool::WebReadPool`] when the store is ephemeral (`db_path == None`).
    pub(super) fn with_conn_readonly<T>(
        &self,
        f: impl FnOnce(&mut Connection) -> Result<T, MemoryError>,
    ) -> Result<T, MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut conn)
    }

    /// Persists a batch of [`crate::telemetry::LlmUsageRecord`] rows into `llm_usage_log` and
    /// atomically updates `llm_usage_daily_rollup` inside a single SQLite transaction.
    pub fn insert_llm_usage_batch(
        &self,
        records: &[crate::telemetry::LlmUsageRecord],
    ) -> Result<(), MemoryError> {
        if records.is_empty() {
            return Ok(());
        }
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        {
            let mut log_stmt = tx.prepare_cached(
                "INSERT INTO llm_usage_log (
                   ts, day_utc, run_id, scope, call_purpose, role, profile_id, model,
                   input_tokens, cached_tokens, cache_write_tokens, output_tokens,
                   cache_hit_pct, latency_ms, post_debounce_ms, gate_action,
                   est_cost_micro_usd, status
                 ) VALUES (
                   ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
                   ?9, ?10, ?11, ?12,
                   ?13, ?14, ?15, ?16,
                   ?17, ?18
                 )",
            )?;
            let mut rollup_stmt = tx.prepare_cached(
                "INSERT INTO llm_usage_daily_rollup (
                   day_utc, scope, role, model, call_count, error_calls,
                   input_tokens, cached_tokens, cache_write_tokens, output_tokens,
                   est_cost_micro_usd
                 ) VALUES (?1, ?2, ?3, ?4, 1, ?5, ?6, ?7, ?8, ?9, ?10)
                 ON CONFLICT(day_utc, scope, role, model) DO UPDATE SET
                   call_count = call_count + 1,
                   error_calls = error_calls + excluded.error_calls,
                   input_tokens = input_tokens + excluded.input_tokens,
                   cached_tokens = cached_tokens + excluded.cached_tokens,
                   cache_write_tokens = cache_write_tokens + excluded.cache_write_tokens,
                   output_tokens = output_tokens + excluded.output_tokens,
                   est_cost_micro_usd = est_cost_micro_usd + excluded.est_cost_micro_usd",
            )?;
            for r in records {
                let err_inc: i64 = if r.status == "error" { 1 } else { 0 };
                log_stmt.execute(params![
                    r.ts,
                    r.day_utc,
                    r.run_id,
                    r.scope,
                    r.call_purpose,
                    r.role,
                    r.profile_id,
                    r.model,
                    i64::from(r.input_tokens),
                    i64::from(r.cached_tokens),
                    i64::from(r.cache_write_tokens),
                    i64::from(r.output_tokens),
                    r.cache_hit_pct,
                    r.latency_ms.min(i64::MAX as u64) as i64,
                    r.post_debounce_ms,
                    r.gate_action,
                    r.est_cost_micro_usd,
                    r.status,
                ])?;
                rollup_stmt.execute(params![
                    r.day_utc,
                    r.scope,
                    r.role,
                    r.model,
                    err_inc,
                    i64::from(r.input_tokens),
                    i64::from(r.cached_tokens),
                    i64::from(r.cache_write_tokens),
                    i64::from(r.output_tokens),
                    r.est_cost_micro_usd,
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Prunes expired rows from `llm_usage_log` and `llm_usage_daily_rollup` based on retention days.
    pub fn prune_old_llm_usage(
        &self,
        today_day_utc: i64,
        raw_days: u32,
        rollup_days: u32,
    ) -> Result<(usize, usize), MemoryError> {
        let raw_cutoff = today_day_utc.saturating_sub(i64::from(raw_days.max(1)));
        let rollup_cutoff = today_day_utc.saturating_sub(i64::from(rollup_days.max(1)));
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let raw_del = conn.execute(
            "DELETE FROM llm_usage_log WHERE day_utc < ?1",
            params![raw_cutoff],
        )?;
        let rollup_del = conn.execute(
            "DELETE FROM llm_usage_daily_rollup WHERE day_utc < ?1",
            params![rollup_cutoff],
        )?;
        Ok((raw_del, rollup_del))
    }

    /// Loads today's accumulated micro-USD spend (global total + per-scope map) from
    /// `llm_usage_daily_rollup` so budget guards survive process restarts.
    pub fn load_today_spend_micro_usd(
        &self,
        today_day_utc: i64,
    ) -> Result<(i64, HashMap<String, i64>), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT scope, COALESCE(SUM(est_cost_micro_usd), 0)
             FROM llm_usage_daily_rollup
             WHERE day_utc = ?1
             GROUP BY scope",
        )?;
        let mut total: i64 = 0;
        let mut per_scope: HashMap<String, i64> = HashMap::new();
        let rows = stmt.query_map(params![today_day_utc], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
        })?;
        for row in rows {
            let (scope, cost) = row?;
            total = total.saturating_add(cost);
            if !scope.is_empty() && scope != "global" {
                per_scope.insert(scope, cost);
            }
        }
        Ok((total, per_scope))
    }

    // =========================================================================
    // RFC-0004 Pillar 3A: Offline Dreaming Auto-Jargon & Lazy `<0.2ms` Matcher
    // =========================================================================

    pub fn apply_dreaming_jargon_patches(
        &self,
        scope: &ActiveScope,
        patches: &[super::jargon::JargonPatchCandidate],
        forbidden_terms: &[String],
        now_ts: i64,
    ) -> Result<super::jargon::JargonUpsertSummary, MemoryError> {
        if !scope.is_group() || patches.is_empty() {
            return Ok(super::jargon::JargonUpsertSummary::default());
        }
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let res = super::jargon::apply_dreaming_jargon_patches_in_conn(
            &mut conn,
            &scope.to_key(),
            patches,
            forbidden_terms,
            now_ts,
        )?;
        if res.accepted > 0 {
            self.jargon_gen.fetch_add(1, Ordering::AcqRel);
        }
        Ok(res)
    }

    /// Lazily compiles and caches a read-only `aho-corasick` matcher per group scope keyed by
    /// `(PRAGMA data_version, local jargon_gen)` so both in-process Dreaming/Recall writes AND
    /// out-of-process CLI edits invalidate immediately with `<0.2ms` online matching.
    /// Returns all normalized frontmatter `triggers` & `secondary_triggers` for the matched Lorebook
    /// `(kb_scope, filename)` keys so Zone 4 jargon deduplication skips terms already covered by Lorebook.
    pub fn lorebook_triggers_for_keys(&self, keys: &[(String, String)]) -> HashSet<String> {
        let mut out = HashSet::new();
        if keys.is_empty() {
            return out;
        }
        let cache = self
            .lorebook_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (kb_scope, filename) in keys {
            if let Some(entries) = cache.get(kb_scope) {
                for entry in entries {
                    if entry.filename == *filename {
                        for trig in entry.triggers.iter().chain(entry.secondary_triggers.iter()) {
                            let norm = trig.trim().to_lowercase();
                            if !norm.is_empty() {
                                out.insert(norm);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    pub fn match_scope_jargon(
        &self,
        scope: &ActiveScope,
        haystack: &str,
        covered_terms_lower: &HashSet<String>,
        max_items: usize,
    ) -> Vec<super::jargon::JargonHit> {
        if !scope.is_group() || haystack.trim().is_empty() || max_items == 0 {
            return Vec::new();
        }
        let scope_key = scope.to_key();
        let local_gen = self.jargon_gen.load(Ordering::Acquire);
        let matcher: Arc<super::jargon::ScopeJargonMatcher> = {
            let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            let data_ver: i64 = conn
                .query_row("PRAGMA data_version", [], |r| r.get(0))
                .unwrap_or(0);
            let cached = self
                .jargon_matcher_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&scope_key)
                .and_then(|(dv, lg, m)| {
                    (*dv == data_ver && *lg == local_gen).then(|| Arc::clone(m))
                });
            if let Some(m) = cached {
                m
            } else {
                let rows = super::jargon::load_active_jargon_for_scope_conn(&conn, &scope_key)
                    .unwrap_or_default();
                let compiled = Arc::new(super::jargon::ScopeJargonMatcher::compile(rows));
                let mut cache = self
                    .jargon_matcher_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if cache.len() >= 128 && !cache.contains_key(&scope_key) {
                    cache.clear();
                }
                cache.insert(scope_key, (data_ver, local_gen, Arc::clone(&compiled)));
                compiled
            }
        };
        matcher.match_text(haystack, covered_terms_lower, max_items)
    }

    pub fn list_scope_jargon(
        &self,
        scope_filter: Option<&str>,
        status_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<super::jargon::ScopeJargonRow>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        super::jargon::list_scope_jargon_conn(&conn, scope_filter, status_filter, limit)
    }

    pub fn update_scope_jargon_admin(
        &self,
        jargon_id: i64,
        status: Option<super::jargon::JargonStatus>,
        meaning: Option<&str>,
        now_ts: i64,
    ) -> Result<bool, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let ok = super::jargon::update_scope_jargon_admin_conn(
            &conn, jargon_id, status, meaning, now_ts,
        )?;
        if ok {
            self.jargon_gen.fetch_add(1, Ordering::AcqRel);
        }
        Ok(ok)
    }

    // =========================================================================
    // RFC-0004 Pillar 3B: On-Demand Attachment Text Cache & Lookup (Recall-Safe)
    // =========================================================================

    pub fn lookup_attachment_text_cache(
        &self,
        scope: &ActiveScope,
        sha256_opt: Option<&str>,
        unique_id_opt: Option<&str>,
        bind_event_id_opt: Option<&str>,
        now_ts: i64,
    ) -> Result<Option<CachedAttachmentText>, MemoryError> {
        let scope_key = scope.to_key();
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let row: Option<CachedAttachmentText> =
            if let Some(sha) = sha256_opt.filter(|s| !s.is_empty()) {
                conn.query_row(
                    "SELECT sha256, file_name, mime_type, extracted_text, char_count, truncated
                 FROM attachment_text_cache
                 WHERE scope = ?1 AND sha256 = ?2",
                    params![scope_key, sha],
                    |r| {
                        Ok(CachedAttachmentText {
                            sha256: r.get(0)?,
                            file_name: r.get(1)?,
                            mime_type: r.get(2)?,
                            extracted_text: r.get(3)?,
                            char_count: r.get::<_, i64>(4)?.max(0) as usize,
                            truncated: r.get::<_, i64>(5)? != 0,
                        })
                    },
                )
                .optional()?
            } else if let Some(uid) = unique_id_opt.filter(|s| !s.is_empty()) {
                conn.query_row(
                    "SELECT sha256, file_name, mime_type, extracted_text, char_count, truncated
                 FROM attachment_text_cache
                 WHERE scope = ?1 AND platform_unique_id = ?2
                 ORDER BY last_used_at DESC LIMIT 1",
                    params![scope_key, uid],
                    |r| {
                        Ok(CachedAttachmentText {
                            sha256: r.get(0)?,
                            file_name: r.get(1)?,
                            mime_type: r.get(2)?,
                            extracted_text: r.get(3)?,
                            char_count: r.get::<_, i64>(4)?.max(0) as usize,
                            truncated: r.get::<_, i64>(5)? != 0,
                        })
                    },
                )
                .optional()?
            } else {
                None
            };

        if let Some(ref hit) = row {
            let _ = conn.execute(
                "UPDATE attachment_text_cache SET last_used_at = ?1 WHERE scope = ?2 AND sha256 = ?3",
                params![now_ts, scope_key, hit.sha256],
            );
            if let Some(eid) = bind_event_id_opt.filter(|s| !s.is_empty()) {
                let is_recalled: bool = conn
                    .query_row(
                        "SELECT EXISTS(SELECT 1 FROM events WHERE scope = ?1 AND event_id = ?2 AND recalled_at IS NOT NULL)
                         OR EXISTS(SELECT 1 FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2)",
                        params![scope_key, eid],
                        |r| r.get::<_, i64>(0),
                    )
                    .unwrap_or(0)
                    != 0;
                if !is_recalled {
                    let _ = conn.execute(
                        "INSERT OR IGNORE INTO attachment_cache_sightings (scope, sha256, event_id)
                         VALUES (?1, ?2, ?3)",
                        params![scope_key, hit.sha256, eid],
                    );
                }
            }
        }
        Ok(row)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store_attachment_text_cache(
        &self,
        scope: &ActiveScope,
        event_id: &str,
        sha256: &str,
        platform_unique_id: Option<&str>,
        file_name: &str,
        mime_type: &str,
        extracted_text: &str,
        truncated: bool,
        now_ts: i64,
    ) -> Result<(), MemoryError> {
        let scope_key = scope.to_key();
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        // Never cache text for an already-recalled or tombstoned event!
        if !event_id.is_empty() {
            let is_recalled: Option<Option<i64>> = tx
                .query_row(
                    "SELECT recalled_at FROM events WHERE scope = ?1 AND event_id = ?2",
                    params![scope_key, event_id],
                    |r| r.get(0),
                )
                .optional()?;
            let has_tombstone: Option<i64> = tx
                .query_row(
                    "SELECT recalled_at FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2 LIMIT 1",
                    params![scope_key, event_id],
                    |r| r.get(0),
                )
                .optional()?;
            if is_recalled.flatten().is_some() || has_tombstone.is_some() {
                return Ok(());
            }
        }
        let capped_text: String = extracted_text.chars().take(32_000).collect();
        let char_count = capped_text.chars().count() as i64;
        let is_trunc = i64::from(truncated || extracted_text.chars().count() > 32_000);
        tx.execute(
            "INSERT INTO attachment_text_cache (
               scope, sha256, platform_unique_id, file_name, mime_type,
               extracted_text, char_count, truncated, created_at, last_used_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?9)
             ON CONFLICT(scope, sha256) DO UPDATE SET
               platform_unique_id = COALESCE(excluded.platform_unique_id, attachment_text_cache.platform_unique_id),
               file_name = excluded.file_name,
               mime_type = excluded.mime_type,
               extracted_text = excluded.extracted_text,
               char_count = excluded.char_count,
               truncated = excluded.truncated,
               last_used_at = excluded.last_used_at",
            params![
                scope_key,
                sha256,
                platform_unique_id,
                file_name,
                mime_type,
                capped_text,
                char_count,
                is_trunc,
                now_ts
            ],
        )?;
        if !event_id.is_empty() {
            tx.execute(
                "INSERT OR IGNORE INTO attachment_cache_sightings (scope, sha256, event_id)
                 VALUES (?1, ?2, ?3)",
                params![scope_key, sha256, event_id],
            )?;
        }
        // Keep per-scope attachment cache bounded to 200 LRU entries.
        tx.execute(
            "DELETE FROM attachment_text_cache
             WHERE scope = ?1 AND sha256 NOT IN (
               SELECT sha256 FROM attachment_text_cache
               WHERE scope = ?1 ORDER BY last_used_at DESC LIMIT 200
             )",
            params![scope_key],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Resolves a recent unrecalled `>= Member` `AttachmentKind::File` attachment in `scope` for
    /// on-demand `read_attachment` (never returning recalled or `UNKNOWN` attachments).
    pub fn find_recent_file_attachment(
        &self,
        scope: &ActiveScope,
        event_id_opt: Option<&str>,
        file_name_hint: Option<&str>,
    ) -> Result<Option<(String, AttachmentRef)>, MemoryError> {
        let scope_key = scope.to_key();
        let needle_eid = event_id_opt.map(str::trim).filter(|s| !s.is_empty());
        let needle_name = file_name_hint
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty());
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT event_id, payload_json
             FROM events
             WHERE scope = ?1
               AND recalled_at IS NULL
               AND event_type = 'message'
               AND trust_tier IN ('OWNER', 'TRUSTED', 'MEMBER')
               AND (?2 IS NULL OR event_id = ?2)
             ORDER BY seq DESC
             LIMIT 40",
        )?;
        let rows: Vec<(String, String)> = stmt
            .query_map(params![scope_key, needle_eid], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let matches_name = |att: &AttachmentRef| -> bool {
            let Some(ref hint) = needle_name else {
                return true;
            };
            att.file_name
                .as_deref()
                .is_some_and(|n| n.to_lowercase().contains(hint))
        };

        for (eid, payload_json) in rows {
            let (atts, rc_opt, fc_opt, _) = parse_rich_payload(&payload_json);
            for a in atts {
                if a.kind == AttachmentKind::File && matches_name(&a) {
                    return Ok(Some((eid, a)));
                }
            }
            if let Some(rc) = rc_opt
                && !rc.unavailable_or_recalled
            {
                let (target_eid, target_allowed) = if !rc.is_external
                    && !rc.target_event_id.is_empty()
                {
                    let target_recalled: bool = conn
                            .query_row(
                                "SELECT EXISTS(SELECT 1 FROM events WHERE scope = ?1 AND event_id = ?2 AND recalled_at IS NOT NULL)
                                 OR EXISTS(SELECT 1 FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2)",
                                params![scope_key, rc.target_event_id],
                                |r| r.get::<_, i64>(0),
                            )
                            .unwrap_or(0)
                            != 0;
                    let target_tier_ok: bool = conn
                            .query_row(
                                "SELECT trust_tier FROM events WHERE scope = ?1 AND event_id = ?2 LIMIT 1",
                                params![scope_key, rc.target_event_id],
                                |r| r.get::<_, String>(0),
                            )
                            .optional()?
                            .is_none_or(|t| matches!(t.as_str(), "OWNER" | "TRUSTED" | "MEMBER"));
                    (
                        rc.target_event_id.clone(),
                        !target_recalled && target_tier_ok,
                    )
                } else {
                    (eid.clone(), true)
                };
                if target_allowed {
                    for a in rc.media {
                        if a.kind == AttachmentKind::File && matches_name(&a) {
                            return Ok(Some((target_eid, a)));
                        }
                    }
                }
            }
            if let Some(fc) = fc_opt {
                for item in fc.items {
                    for a in item.attachments {
                        if a.kind == AttachmentKind::File && matches_name(&a) {
                            return Ok(Some((eid, a)));
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    /// Notification handle signaled whenever `wiki_chunks` changes (0ms non-blocking trigger for background `EmbeddingIndexer`).
    pub fn wiki_dirty_notify(&self) -> Arc<Notify> {
        Arc::clone(&self.wiki_dirty_notify)
    }

    /// Rebuilds legacy whole-heading `wiki_chunks` rows lacking `chunk_hash` from the latest
    /// non-redacted `wiki_snapshots` so upgraded databases immediately get per-entry chunking.
    fn rebuild_legacy_wiki_chunks_if_needed(&self) -> Result<(), MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let has_legacy: i64 = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM wiki_chunks WHERE chunk_hash = '')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        if has_legacy == 0 {
            return Ok(());
        }
        let rows: Vec<(String, String, String, String)> = {
            let mut stmt = conn.prepare(
                "SELECT s.scope, s.filename, s.sha256, b.content
                 FROM wiki_snapshots s
                 JOIN wiki_blobs b ON b.sha256 = s.sha256
                 WHERE b.redacted_at IS NULL
                   AND s.at_seq = (
                       SELECT MAX(s2.at_seq)
                       FROM wiki_snapshots s2
                       WHERE s2.scope = s.scope AND s2.filename = s.filename
                   )",
            )?;
            stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
                .collect::<Result<Vec<_>, _>>()?
        };
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM wiki_chunks", [])?;
        for (scope_key, fname_str, sha, content) in rows {
            let Some(fname) = WikiFilename::from_str_name(&fname_str) else {
                continue;
            };
            for chunk in split_markdown_chunks_for_file(fname, &content) {
                let seg = self.segment_text(&format!("{} {}", chunk.heading, chunk.raw_excerpt));
                tx.execute(
                    "INSERT INTO wiki_chunks (scope, filename, heading, raw_excerpt, text_segmented, source_sha256, chunk_hash, section_prior)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                    params![
                        scope_key,
                        fname.as_str(),
                        chunk.heading,
                        chunk.raw_excerpt,
                        seg,
                        sha,
                        chunk.chunk_hash,
                        chunk.section_prior,
                    ],
                )?;
            }
        }
        tx.commit()?;
        self.wiki_dirty_notify.notify_one();
        Ok(())
    }

    pub fn segment_text(&self, text: &str) -> String {
        let tokens = self.jieba.cut_for_search(text, true);
        tokens
            .into_iter()
            .map(|t| t.word.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Ingests structured `scope_expressions` cues from Dreaming Pass 2 (`group/*` only).
    pub fn apply_dreaming_expression_cues(
        &self,
        scope: &ActiveScope,
        candidates: &[crate::memory::expressions::ExpressionCueCandidate],
        forbidden_terms: &[String],
        now_ts: i64,
    ) -> Result<crate::memory::expressions::ExpressionApplySummary, MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let summary = crate::memory::expressions::apply_dreaming_expression_cues_in_tx(
            &tx,
            &scope.to_key(),
            candidates,
            forbidden_terms,
            now_ts,
        )?;
        tx.commit()?;
        Ok(summary)
    }

    /// Fetches a single `scope_expressions` row directly by primary key `expr_id`.
    pub fn get_scope_expression(
        &self,
        expr_id: i64,
    ) -> Result<Option<crate::memory::expressions::ScopeExpressionRow>, MemoryError> {
        self.with_read_conn(|conn| {
            crate::memory::expressions::get_scope_expression_in_conn(conn, expr_id)
        })
    }

    /// Lists `scope_expressions` rows (read-only WAL pool).
    pub fn list_scope_expressions(
        &self,
        scope_filter: Option<&str>,
        status_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::memory::expressions::ScopeExpressionRow>, MemoryError> {
        self.with_read_conn(|conn| {
            Ok(crate::memory::expressions::list_scope_expressions_in_conn(
                conn,
                scope_filter,
                status_filter,
                limit,
            )?)
        })
    }

    /// Loads top active/pinned expression cues strictly for a `group/*` scope (WAL read pool).
    pub fn load_active_group_expressions(
        &self,
        scope: &ActiveScope,
        limit: usize,
    ) -> Result<Vec<crate::memory::expressions::ScopeExpressionRow>, MemoryError> {
        if !scope.is_group() {
            return Ok(Vec::new());
        }
        let sc_key = scope.to_key();
        self.with_read_conn(|conn| {
            Ok(
                crate::memory::expressions::load_active_group_expressions_in_conn(
                    conn, &sc_key, limit,
                )?,
            )
        })
    }

    /// Applies an admin curation action (`pin | approve | reject | edit`) to a `scope_expressions` row.
    pub fn update_scope_expression_admin(
        &self,
        expr_id: i64,
        action: &str,
        new_situation: Option<&str>,
        new_style_cue: Option<&str>,
        forbidden_terms: &[String],
        now_ts: i64,
    ) -> Result<Option<crate::memory::expressions::ScopeExpressionRow>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        crate::memory::expressions::update_scope_expression_admin_in_conn(
            &conn,
            expr_id,
            action,
            new_situation,
            new_style_cue,
            forbidden_terms,
            now_ts,
        )
    }
}

fn latest_scope_seq(
    tx: &rusqlite::Transaction<'_>,
    scope: &MemoryScope,
) -> Result<i64, rusqlite::Error> {
    match scope {
        MemoryScope::SelfPublic | MemoryScope::OwnerCanonical => {
            tx.query_row("SELECT COALESCE(MAX(seq), 0) FROM events", [], |r| r.get(0))
        }
        MemoryScope::Active(active) => tx.query_row(
            "SELECT COALESCE(MAX(seq), 0) FROM events WHERE scope = ?1",
            params![active.to_key()],
            |r| r.get(0),
        ),
    }
}

fn default_knowledge_root_for(wiki_root: &Path) -> PathBuf {
    wiki_root
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join("knowledge"))
        .unwrap_or_else(|| PathBuf::from("data/knowledge"))
}

pub(super) fn sha256_hex(s: &str) -> String {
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
