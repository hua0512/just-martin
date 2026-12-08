//! V2 SQLite storage extensions on `ScopedMemoryStore` for:
//! - Cryptographic MCP tool pins (`mcp_tool_pins`) + `PRAGMA data_version` hot sync + `mcp_tool` embeddings;
//! - Group-scoped & curated-pack sticker bank (`sticker_bank`, `sticker_sightings`, `sticker_bank_fts`, `sticker` embeddings);
//! - Scoped image & Vision understanding cache (`media_understanding_cache`, `media_cache_sightings`);
//! - Atomic recall erasure invoked inside `ScopedMemoryStore::tombstone_recall` while holding `disk_io_lock`.

use crate::core::types::{ActiveScope, WikiChunkHit, WikiFilename};
use crate::memory::store::{
    MemoryError, ScopedMemoryStore, format_wiki_embed_text, sha256_hex,
    split_markdown_chunks_for_file,
};
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Per-chat-scope sticker stats map keyed by `(sticker_scope, phash)` -> `(sent_count, feedback_score, last_sent_at)`.
pub type StickerScopeStatsMap = HashMap<(String, String), (i64, f64, i64)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpPinStatus {
    Pending,
    Approved,
    Quarantined,
}

impl McpPinStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "PENDING",
            Self::Approved => "APPROVED",
            Self::Quarantined => "QUARANTINED",
        }
    }

    pub fn from_db(s: &str) -> Self {
        match s {
            "APPROVED" => Self::Approved,
            "QUARANTINED" => Self::Quarantined,
            _ => Self::Pending,
        }
    }
}

#[derive(Debug, Clone)]
pub struct McpToolPinRecord {
    pub server_id: String,
    pub tool_name: String,
    pub canonical_id: String,
    pub schema_sha256: String,
    pub status: McpPinStatus,
    pub quarantine_reason: Option<String>,
    pub description: String,
    pub input_schema_json: String,
    pub destructive_hint: bool,
    pub first_seen_at: i64,
    pub approved_at: Option<i64>,
    pub last_seen_at: i64,
}

#[derive(Debug, Clone)]
pub struct PendingMcpToolEmbed {
    pub canonical_id: String,
    pub schema_sha256: String,
    pub embed_text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StickerStatus {
    Candidate,
    Active,
    Rejected,
}

impl StickerStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Candidate => "CANDIDATE",
            Self::Active => "ACTIVE",
            Self::Rejected => "REJECTED",
        }
    }

    pub fn from_db(s: &str) -> Self {
        match s {
            "ACTIVE" => Self::Active,
            "REJECTED" => Self::Rejected,
            _ => Self::Candidate,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StickerRecord {
    pub sticker_id: i64,
    pub scope: String,
    pub phash: String,
    pub sha256: String,
    pub status: StickerStatus,
    pub reject_reason: Option<String>,
    pub file_path: String,
    pub platform_ref: Option<String>,
    pub platform_unique_id: Option<String>,
    pub media_kind: String,
    pub mime_type: String,
    pub is_animated: bool,
    pub visual_desc: Option<String>,
    pub ocr_text: Option<String>,
    pub vibe_tags_seg: String,
    pub usage_example: Option<String>,
    pub emotion_fit: Vec<String>,
    pub forbidden_tempos: Vec<String>,
    pub seen_count: i64,
    pub distinct_senders: i64,
    pub sent_count: i64,
    pub feedback_score: f64,
    pub pinned: bool,
    pub created_at: i64,
    pub last_seen_at: i64,
    pub last_sent_at: i64,
}

#[derive(Debug, Clone)]
pub struct StickerIntakeRequest {
    pub scope: String,
    pub phash: String,
    pub sha256: String,
    pub file_path: String,
    pub platform_ref: Option<String>,
    pub platform_unique_id: Option<String>,
    pub media_kind: String,
    pub mime_type: String,
    pub is_animated: bool,
    pub event_id: String,
    pub actor_id: String,
    pub now_ts: i64,
}

#[derive(Debug, Clone)]
pub struct StickerIntakeOutcome {
    pub inserted_or_merged: bool,
    pub already_active_or_rejected: bool,
    /// True ONLY when a brand-new `sticker_bank` row was inserted owning `req.file_path`.
    /// When `false` (merged into existing row, rejected, or cap-rejected), the caller MUST
    /// immediately unlink any temporary `req.file_path` it wrote to avoid zombie files!
    pub stored_new_file: bool,
    pub evicted_paths: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct StickerCurationUpdate {
    pub scope: String,
    pub phash: String,
    pub status: StickerStatus,
    pub reject_reason: Option<String>,
    pub visual_desc: Option<String>,
    pub ocr_text: Option<String>,
    pub vibe_tags_seg: String,
    pub usage_example: Option<String>,
    pub emotion_fit: Vec<String>,
    pub forbidden_tempos: Vec<String>,
    pub now_ts: i64,
}

#[derive(Debug, Clone)]
pub struct CuratedPackUpsert {
    pub phash: String,
    pub sha256: String,
    pub file_path: String,
    pub media_kind: String,
    pub mime_type: String,
    pub is_animated: bool,
    pub visual_desc: String,
    pub ocr_text: Option<String>,
    pub vibe_tags_seg: String,
    pub usage_example: Option<String>,
    pub emotion_fit: Vec<String>,
    pub forbidden_tempos: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct PendingStickerEmbed {
    pub scope: String,
    pub phash: String,
    pub sha256: String,
    pub embed_text: String,
}

#[derive(Debug, Clone)]
pub struct MediaCacheEntry {
    pub scope: String,
    pub sha256: String,
    pub platform_unique_id: Option<String>,
    pub phash: Option<String>,
    pub mime_type: String,
    pub summary_text: String,
    pub is_complex_detail: bool,
    pub cached_thumb_path: Option<String>,
    pub created_at: i64,
    pub last_hit_at: i64,
}

#[derive(Debug, Clone)]
pub struct MediaCacheUpsert {
    pub scope: String,
    pub sha256: String,
    pub platform_unique_id: Option<String>,
    pub phash: Option<String>,
    pub mime_type: String,
    pub summary_text: String,
    pub is_complex_detail: bool,
    pub cached_thumb_path: Option<String>,
}

fn parse_string_vec_json(raw: &str, fallback: &[&str]) -> Vec<String> {
    serde_json::from_str::<Vec<String>>(raw)
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| fallback.iter().map(|s| (*s).to_string()).collect())
}

fn row_to_sticker(r: &rusqlite::Row<'_>) -> rusqlite::Result<StickerRecord> {
    let emotion_raw: String = r.get(16)?;
    let forbidden_raw: String = r.get(17)?;
    Ok(StickerRecord {
        sticker_id: r.get(0)?,
        scope: r.get(1)?,
        phash: r.get(2)?,
        sha256: r.get(3)?,
        status: StickerStatus::from_db(&r.get::<_, String>(4)?),
        reject_reason: r.get(5)?,
        file_path: r.get(6)?,
        platform_ref: r.get(7)?,
        platform_unique_id: r.get(8)?,
        media_kind: r.get(9)?,
        mime_type: r.get(10)?,
        is_animated: r.get::<_, i64>(11)? != 0,
        visual_desc: r.get(12)?,
        ocr_text: r.get(13)?,
        vibe_tags_seg: r.get(14)?,
        usage_example: r.get(15)?,
        emotion_fit: parse_string_vec_json(&emotion_raw, &["playful", "neutral"]),
        forbidden_tempos: parse_string_vec_json(&forbidden_raw, &["somber"]),
        seen_count: r.get(18)?,
        distinct_senders: r.get(19)?,
        sent_count: r.get(20)?,
        feedback_score: r.get(21)?,
        pinned: r.get::<_, i64>(22)? != 0,
        created_at: r.get(23)?,
        last_seen_at: r.get(24)?,
        last_sent_at: r.get(25)?,
    })
}

const STICKER_SELECT_COLS: &str = "sticker_id, scope, phash, sha256, status, reject_reason,
  file_path, platform_ref, platform_unique_id, media_kind, mime_type, is_animated,
  visual_desc, ocr_text, vibe_tags_seg, usage_example, emotion_fit_json, forbidden_tempos_json,
  seen_count, distinct_senders, sent_count, feedback_score, pinned, created_at, last_seen_at, last_sent_at";

fn build_fts_or_query(terms: &[String]) -> Option<String> {
    let mut cleaned = Vec::new();
    let mut seen = HashSet::new();
    for raw in terms {
        let t: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        let trimmed = t.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_lowercase();
        if seen.insert(lower.clone()) {
            cleaned.push(format!("\"{}\"", lower.replace('"', "")));
            if cleaned.len() >= 18 {
                break;
            }
        }
    }
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.join(" OR "))
    }
}

/// Atomically scrubs sticker sightings and media-cache sightings tied to a recalled event.
/// Must be called INSIDE `ScopedMemoryStore::tombstone_recall` while holding `disk_io_lock`.
/// Returns all disk file paths that became orphaned and must be unlinked post-commit.
pub(super) fn scrub_stickers_and_media_cache_for_event_in_conn(
    conn: &Connection,
    scope_key: &str,
    target_event_id: &str,
) -> Result<Vec<String>, MemoryError> {
    let mut unlink_paths = Vec::new();

    // 1. Sticker sightings & orphaned sticker rows
    let affected_phashes: Vec<String> = {
        let mut stmt =
            conn.prepare("SELECT phash FROM sticker_sightings WHERE scope = ?1 AND event_id = ?2")?;
        stmt.query_map(params![scope_key, target_event_id], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };

    if !affected_phashes.is_empty() {
        conn.execute(
            "DELETE FROM sticker_sightings WHERE scope = ?1 AND event_id = ?2",
            params![scope_key, target_event_id],
        )?;
        for phash in affected_phashes {
            let (remaining, distinct_senders): (i64, i64) = conn.query_row(
                "SELECT COUNT(*), COUNT(DISTINCT actor_id)
                 FROM sticker_sightings
                 WHERE scope = ?1 AND phash = ?2",
                params![scope_key, phash],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            if remaining == 0 {
                let row: Option<(String, i64)> = conn
                    .query_row(
                        "SELECT file_path, pinned FROM sticker_bank WHERE scope = ?1 AND phash = ?2",
                        params![scope_key, phash],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .optional()?;
                if let Some((fp, pinned)) = row
                    && pinned == 0
                {
                    conn.execute(
                        "DELETE FROM sticker_bank WHERE scope = ?1 AND phash = ?2",
                        params![scope_key, phash],
                    )?;
                    conn.execute(
                        "DELETE FROM memory_embeddings
                         WHERE scope = ?1 AND source_kind = 'sticker' AND source_key = ?2",
                        params![scope_key, phash],
                    )?;
                    if !fp.is_empty() {
                        unlink_paths.push(fp);
                    }
                }
            } else {
                conn.execute(
                    "UPDATE sticker_bank
                     SET seen_count = ?3, distinct_senders = ?4
                     WHERE scope = ?1 AND phash = ?2",
                    params![scope_key, phash, remaining, distinct_senders.max(1)],
                )?;
            }
        }
    }

    // 2. Scoped media understanding cache sightings
    let affected_shas: Vec<String> = {
        let mut stmt = conn.prepare(
            "SELECT sha256 FROM media_cache_sightings WHERE scope = ?1 AND event_id = ?2",
        )?;
        stmt.query_map(params![scope_key, target_event_id], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };

    if !affected_shas.is_empty() {
        conn.execute(
            "DELETE FROM media_cache_sightings WHERE scope = ?1 AND event_id = ?2",
            params![scope_key, target_event_id],
        )?;
        for sha in affected_shas {
            let remaining: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_cache_sightings WHERE scope = ?1 AND sha256 = ?2",
                params![scope_key, sha],
                |r| r.get(0),
            )?;
            if remaining == 0 {
                let thumb: Option<Option<String>> = conn
                    .query_row(
                        "SELECT cached_thumb_path FROM media_understanding_cache
                         WHERE scope = ?1 AND sha256 = ?2",
                        params![scope_key, sha],
                        |r| r.get(0),
                    )
                    .optional()?;
                conn.execute(
                    "DELETE FROM media_understanding_cache WHERE scope = ?1 AND sha256 = ?2",
                    params![scope_key, sha],
                )?;
                if let Some(Some(tp)) = thumb
                    && !tp.is_empty()
                {
                    unlink_paths.push(tp);
                }
            }
        }
    }

    Ok(unlink_paths)
}

impl ScopedMemoryStore {
    /// Exposes `jieba-rs` CJK + ASCII tokenization for sticker & MCP FTS5 indexing/querying.
    pub fn segment_for_search(&self, text: &str) -> String {
        self.segment_text(text)
    }

    pub fn segment_terms_for_query(&self, text: &str) -> Vec<String> {
        self.jieba
            .cut_for_search(text, true)
            .into_iter()
            .map(|t| t.word.trim())
            .filter(|w| !w.is_empty())
            .map(str::to_string)
            .collect()
    }

    /// Reads SQLite `PRAGMA data_version` to detect cross-process commits (e.g., CLI `mcp revoke`).
    pub fn pragma_data_version(&self) -> Result<i64, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let v: i64 = conn.query_row("PRAGMA data_version", [], |r| r.get(0))?;
        Ok(v)
    }

    // =========================================================================
    // MCP Tool Pins & MCP Tool Embeddings
    // =========================================================================

    pub fn load_mcp_tool_pins(&self) -> Result<Vec<McpToolPinRecord>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT server_id, tool_name, canonical_id, schema_sha256, status,
                    quarantine_reason, description, input_schema_json, destructive_hint,
                    first_seen_at, approved_at, last_seen_at
             FROM mcp_tool_pins
             ORDER BY server_id ASC, tool_name ASC",
        )?;
        let rows = stmt
            .query_map([], |r| {
                Ok(McpToolPinRecord {
                    server_id: r.get(0)?,
                    tool_name: r.get(1)?,
                    canonical_id: r.get(2)?,
                    schema_sha256: r.get(3)?,
                    status: McpPinStatus::from_db(&r.get::<_, String>(4)?),
                    quarantine_reason: r.get(5)?,
                    description: r.get(6)?,
                    input_schema_json: r.get(7)?,
                    destructive_hint: r.get::<_, i64>(8)? != 0,
                    first_seen_at: r.get(9)?,
                    approved_at: r.get(10)?,
                    last_seen_at: r.get(11)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn upsert_mcp_tool_pin(&self, pin: &McpToolPinRecord) -> Result<(), MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO mcp_tool_pins
               (server_id, tool_name, canonical_id, schema_sha256, status,
                quarantine_reason, description, input_schema_json, destructive_hint,
                first_seen_at, approved_at, last_seen_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
             ON CONFLICT(server_id, tool_name) DO UPDATE SET
               canonical_id = excluded.canonical_id,
               schema_sha256 = excluded.schema_sha256,
               status = excluded.status,
               quarantine_reason = excluded.quarantine_reason,
               description = excluded.description,
               input_schema_json = excluded.input_schema_json,
               destructive_hint = excluded.destructive_hint,
               approved_at = excluded.approved_at,
               last_seen_at = excluded.last_seen_at",
            params![
                pin.server_id,
                pin.tool_name,
                pin.canonical_id,
                pin.schema_sha256,
                pin.status.as_str(),
                pin.quarantine_reason,
                pin.description,
                pin.input_schema_json,
                i64::from(pin.destructive_hint),
                pin.first_seen_at,
                pin.approved_at,
                pin.last_seen_at,
            ],
        )?;
        if pin.status != McpPinStatus::Approved {
            tx.execute(
                "DELETE FROM memory_embeddings
                 WHERE scope = 'self' AND source_kind = 'mcp_tool' AND source_key = ?1",
                params![pin.canonical_id],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Updates MCP pin statuses safely:
    /// - NEVER approves rows quarantined for `poisoned_metadata%`;
    /// - When approving without `allow_reapprove_quarantined`, ONLY approves `PENDING` rows
    ///   (preventing blind `mcp approve --all` from activating rug-pulled `QUARANTINED` tools);
    /// - When quarantining/revoking, transactionally purges `memory_embeddings('mcp_tool')`.
    pub fn set_mcp_tool_pin_status(
        &self,
        server_id: &str,
        tool_name: Option<&str>,
        status: McpPinStatus,
        quarantine_reason: Option<&str>,
        now_ts: i64,
        allow_reapprove_quarantined: bool,
    ) -> Result<usize, MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let approved_at = if status == McpPinStatus::Approved {
            Some(now_ts)
        } else {
            None
        };
        let changed = match (tool_name, status) {
            (Some(t), McpPinStatus::Approved) if !allow_reapprove_quarantined => tx.execute(
                "UPDATE mcp_tool_pins
                 SET status = 'APPROVED', quarantine_reason = NULL, approved_at = COALESCE(?3, approved_at), last_seen_at = ?4
                 WHERE server_id = ?1 AND tool_name = ?2
                   AND status = 'PENDING'
                   AND (quarantine_reason IS NULL OR quarantine_reason NOT LIKE 'poisoned_metadata%')",
                params![server_id, t, approved_at, now_ts],
            )?,
            (Some(t), McpPinStatus::Approved) => tx.execute(
                "UPDATE mcp_tool_pins
                 SET status = 'APPROVED', quarantine_reason = NULL, approved_at = COALESCE(?3, approved_at), last_seen_at = ?4
                 WHERE server_id = ?1 AND tool_name = ?2
                   AND (quarantine_reason IS NULL OR quarantine_reason NOT LIKE 'poisoned_metadata%')",
                params![server_id, t, approved_at, now_ts],
            )?,
            (None, McpPinStatus::Approved) if !allow_reapprove_quarantined => tx.execute(
                "UPDATE mcp_tool_pins
                 SET status = 'APPROVED', quarantine_reason = NULL, approved_at = COALESCE(?2, approved_at), last_seen_at = ?3
                 WHERE server_id = ?1
                   AND status = 'PENDING'
                   AND (quarantine_reason IS NULL OR quarantine_reason NOT LIKE 'poisoned_metadata%')",
                params![server_id, approved_at, now_ts],
            )?,
            (None, McpPinStatus::Approved) => tx.execute(
                "UPDATE mcp_tool_pins
                 SET status = 'APPROVED', quarantine_reason = NULL, approved_at = COALESCE(?2, approved_at), last_seen_at = ?3
                 WHERE server_id = ?1
                   AND (quarantine_reason IS NULL OR quarantine_reason NOT LIKE 'poisoned_metadata%')",
                params![server_id, approved_at, now_ts],
            )?,
            (Some(t), _) => {
                let n = tx.execute(
                    "UPDATE mcp_tool_pins
                     SET status = ?3, quarantine_reason = ?4, last_seen_at = ?5
                     WHERE server_id = ?1 AND tool_name = ?2",
                    params![server_id, t, status.as_str(), quarantine_reason, now_ts],
                )?;
                tx.execute(
                    "DELETE FROM memory_embeddings
                     WHERE scope = 'self' AND source_kind = 'mcp_tool'
                       AND source_key IN (
                         SELECT canonical_id FROM mcp_tool_pins WHERE server_id = ?1 AND tool_name = ?2
                       )",
                    params![server_id, t],
                )?;
                n
            }
            (None, _) => {
                let n = tx.execute(
                    "UPDATE mcp_tool_pins
                     SET status = ?2, quarantine_reason = ?3, last_seen_at = ?4
                     WHERE server_id = ?1",
                    params![server_id, status.as_str(), quarantine_reason, now_ts],
                )?;
                tx.execute(
                    "DELETE FROM memory_embeddings
                     WHERE scope = 'self' AND source_kind = 'mcp_tool'
                       AND source_key IN (
                         SELECT canonical_id FROM mcp_tool_pins WHERE server_id = ?1
                       )",
                    params![server_id],
                )?;
                n
            }
        };
        tx.commit()?;
        Ok(changed)
    }

    pub fn list_unembedded_approved_mcp_tools(
        &self,
        model_fingerprint: &str,
        limit: usize,
    ) -> Result<Vec<PendingMcpToolEmbed>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT p.canonical_id, p.server_id, p.tool_name, p.schema_sha256, p.description
             FROM mcp_tool_pins p
             LEFT JOIN memory_embeddings e
               ON e.scope = 'self'
              AND e.source_kind = 'mcp_tool'
              AND e.source_key = p.canonical_id
              AND e.model_fingerprint = ?1
             WHERE p.status = 'APPROVED'
               AND (e.source_key IS NULL OR e.source_sha256 != p.schema_sha256)
             ORDER BY p.canonical_id ASC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![model_fingerprint, limit as i64], |r| {
                let canonical_id: String = r.get(0)?;
                let server_id: String = r.get(1)?;
                let tool_name: String = r.get(2)?;
                let schema_sha256: String = r.get(3)?;
                let desc: String = r.get(4)?;
                Ok(PendingMcpToolEmbed {
                    canonical_id,
                    schema_sha256,
                    embed_text: format!("{server_id} {tool_name}: {desc}"),
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn upsert_mcp_tool_embeddings(
        &self,
        model_fingerprint: &str,
        items: &[(String, String, Vec<u8>)], // (canonical_id, content_sha256, vec_i8)
        now_ts: i64,
    ) -> Result<usize, MemoryError> {
        if items.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let mut written = 0usize;
        for (canonical_id, sha, vec_i8) in items {
            let dims = vec_i8.len();
            if !(64..=1536).contains(&dims) {
                continue;
            }
            // CAS guard: only write vector if the tool pin is still APPROVED at the exact schema_sha256!
            written += tx.execute(
                "INSERT OR REPLACE INTO memory_embeddings
                   (scope, source_kind, source_key, source_sha256, model_fingerprint, dims, vec_i8, updated_at)
                 SELECT 'self', 'mcp_tool', ?1, ?2, ?3, ?4, ?5, ?6
                 WHERE EXISTS (
                   SELECT 1 FROM mcp_tool_pins
                   WHERE canonical_id = ?1 AND schema_sha256 = ?2 AND status = 'APPROVED'
                 )",
                params![canonical_id, sha, model_fingerprint, dims as i64, vec_i8, now_ts],
            )?;
        }
        tx.commit()?;
        Ok(written)
    }

    pub fn load_mcp_tool_embeddings(
        &self,
        model_fingerprint: &str,
    ) -> Result<HashMap<String, (String, Vec<u8>)>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT source_key, source_sha256, vec_i8
             FROM memory_embeddings
             WHERE scope = 'self' AND source_kind = 'mcp_tool' AND model_fingerprint = ?1",
        )?;
        let rows = stmt
            .query_map(params![model_fingerprint], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    (r.get::<_, String>(1)?, r.get::<_, Vec<u8>>(2)?),
                ))
            })?
            .collect::<Result<HashMap<_, _>, _>>()?;
        Ok(rows)
    }

    // =========================================================================
    // Sticker Bank, Sightings, FTS5 & Embeddings
    // =========================================================================

    pub fn lookup_sticker_by_unique_id(
        &self,
        scope_key: &str,
        platform_unique_id: &str,
    ) -> Result<Option<StickerRecord>, MemoryError> {
        if platform_unique_id.trim().is_empty() {
            return Ok(None);
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let sql = format!(
            "SELECT {STICKER_SELECT_COLS}
             FROM sticker_bank
             WHERE scope = ?1 AND platform_unique_id = ?2
             LIMIT 1"
        );
        Ok(conn
            .query_row(&sql, params![scope_key, platform_unique_id], row_to_sticker)
            .optional()?)
    }

    pub fn lookup_sticker_by_sha256(
        &self,
        scope_key: &str,
        sha256: &str,
    ) -> Result<Option<StickerRecord>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let sql = format!(
            "SELECT {STICKER_SELECT_COLS}
             FROM sticker_bank
             WHERE scope = ?1 AND sha256 = ?2
             LIMIT 1"
        );
        Ok(conn
            .query_row(&sql, params![scope_key, sha256], row_to_sticker)
            .optional()?)
    }

    pub fn list_scope_sticker_hashes(
        &self,
        scope_key: &str,
    ) -> Result<Vec<(String, String, StickerStatus)>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt =
            conn.prepare("SELECT phash, sha256, status FROM sticker_bank WHERE scope = ?1")?;
        let rows = stmt
            .query_map(params![scope_key], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    StickerStatus::from_db(&r.get::<_, String>(2)?),
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Verifies event is persisted and unrecalled in the same transaction before recording a sighting merge.
    #[allow(clippy::too_many_arguments)]
    pub fn record_sticker_sighting_merge(
        &self,
        scope_key: &str,
        phash: &str,
        event_id: &str,
        actor_id: &str,
        platform_ref: Option<&str>,
        platform_unique_id: Option<&str>,
        now_ts: i64,
    ) -> Result<bool, MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let event_alive: bool = tx.query_row(
            "SELECT EXISTS(
               SELECT 1 FROM events
               WHERE scope = ?1 AND event_id = ?2 AND event_type = 'message' AND recalled_at IS NULL
             ) AND NOT EXISTS(
               SELECT 1 FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2
             )",
            params![scope_key, event_id],
            |r| r.get(0),
        )?;
        if !event_alive {
            return Ok(false);
        }
        tx.execute(
            "INSERT OR IGNORE INTO sticker_sightings (scope, phash, event_id, actor_id, seen_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![scope_key, phash, event_id, actor_id, now_ts],
        )?;
        let (seen, distinct): (i64, i64) = tx.query_row(
            "SELECT COUNT(*), COUNT(DISTINCT actor_id)
             FROM sticker_sightings
             WHERE scope = ?1 AND phash = ?2",
            params![scope_key, phash],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        tx.execute(
            "UPDATE sticker_bank
             SET seen_count = MAX(seen_count, ?3),
                 distinct_senders = MAX(distinct_senders, ?4),
                 last_seen_at = MAX(last_seen_at, ?5),
                 platform_ref = COALESCE(?6, platform_ref),
                 platform_unique_id = COALESCE(?7, platform_unique_id)
             WHERE scope = ?1 AND phash = ?2",
            params![
                scope_key,
                phash,
                seen.max(1),
                distinct.max(1),
                now_ts,
                platform_ref,
                platform_unique_id
            ],
        )?;
        tx.commit()?;
        Ok(true)
    }

    /// Inserts a new `CANDIDATE` sticker (or merges on conflict) atomically only if the triggering
    /// event is persisted and unrecalled, while bounding pending `CANDIDATE` rows per-scope and globally.
    pub fn record_sticker_candidate_if_not_recalled(
        &self,
        req: &StickerIntakeRequest,
        max_pending_per_scope: usize,
        max_pending_global: usize,
    ) -> Result<StickerIntakeOutcome, MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;

        let event_alive: bool = tx.query_row(
            "SELECT EXISTS(
               SELECT 1 FROM events
               WHERE scope = ?1 AND event_id = ?2 AND event_type = 'message' AND recalled_at IS NULL
             ) AND NOT EXISTS(
               SELECT 1 FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2
             )",
            params![req.scope, req.event_id],
            |r| r.get(0),
        )?;
        if !event_alive {
            return Ok(StickerIntakeOutcome {
                inserted_or_merged: false,
                already_active_or_rejected: false,
                stored_new_file: false,
                evicted_paths: Vec::new(),
            });
        }

        let existing_status: Option<String> = tx
            .query_row(
                "SELECT status FROM sticker_bank WHERE scope = ?1 AND phash = ?2",
                params![req.scope, req.phash],
                |r| r.get(0),
            )
            .optional()?;

        if let Some(st_str) = existing_status {
            let st = StickerStatus::from_db(&st_str);
            if st == StickerStatus::Rejected {
                return Ok(StickerIntakeOutcome {
                    inserted_or_merged: false,
                    already_active_or_rejected: true,
                    stored_new_file: false,
                    evicted_paths: Vec::new(),
                });
            }
            tx.execute(
                "INSERT OR IGNORE INTO sticker_sightings (scope, phash, event_id, actor_id, seen_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![req.scope, req.phash, req.event_id, req.actor_id, req.now_ts],
            )?;
            let (seen, distinct): (i64, i64) = tx.query_row(
                "SELECT COUNT(*), COUNT(DISTINCT actor_id)
                 FROM sticker_sightings WHERE scope = ?1 AND phash = ?2",
                params![req.scope, req.phash],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            tx.execute(
                "UPDATE sticker_bank
                 SET seen_count = MAX(seen_count, ?3),
                     distinct_senders = MAX(distinct_senders, ?4),
                     last_seen_at = MAX(last_seen_at, ?5),
                     platform_ref = COALESCE(?6, platform_ref),
                     platform_unique_id = COALESCE(?7, platform_unique_id)
                 WHERE scope = ?1 AND phash = ?2",
                params![
                    req.scope,
                    req.phash,
                    seen.max(1),
                    distinct.max(1),
                    req.now_ts,
                    req.platform_ref,
                    req.platform_unique_id
                ],
            )?;
            tx.commit()?;
            return Ok(StickerIntakeOutcome {
                inserted_or_merged: true,
                already_active_or_rejected: st == StickerStatus::Active,
                stored_new_file: false,
                evicted_paths: Vec::new(),
            });
        }

        // Enforce bounded pending CANDIDATE buffer (evicting oldest single-sighting candidate when full)
        let mut evicted_paths = Vec::new();
        let scope_pending: i64 = tx.query_row(
            "SELECT COUNT(*) FROM sticker_bank WHERE scope = ?1 AND status = 'CANDIDATE'",
            params![req.scope],
            |r| r.get(0),
        )?;
        if max_pending_per_scope > 0 && scope_pending as usize >= max_pending_per_scope {
            let victim: Option<(String, String)> = tx
                .query_row(
                    "SELECT phash, file_path FROM sticker_bank
                     WHERE scope = ?1 AND status = 'CANDIDATE' AND seen_count <= 1 AND pinned = 0
                     ORDER BY last_seen_at ASC LIMIT 1",
                    params![req.scope],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            if let Some((vp, vfp)) = victim {
                tx.execute(
                    "DELETE FROM sticker_bank WHERE scope = ?1 AND phash = ?2",
                    params![req.scope, vp],
                )?;
                if !vfp.is_empty() {
                    evicted_paths.push(vfp);
                }
            } else {
                // Transaction rolls back on drop; NEVER return uncommitted evicted_paths!
                return Ok(StickerIntakeOutcome {
                    inserted_or_merged: false,
                    already_active_or_rejected: false,
                    stored_new_file: false,
                    evicted_paths: Vec::new(),
                });
            }
        }

        let global_pending: i64 = tx.query_row(
            "SELECT COUNT(*) FROM sticker_bank WHERE status = 'CANDIDATE'",
            [],
            |r| r.get(0),
        )?;
        if max_pending_global > 0 && global_pending as usize >= max_pending_global {
            let victim: Option<(String, String, String)> = tx
                .query_row(
                    "SELECT scope, phash, file_path FROM sticker_bank
                     WHERE status = 'CANDIDATE' AND seen_count <= 1 AND pinned = 0
                     ORDER BY last_seen_at ASC LIMIT 1",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;
            if let Some((vs, vp, vfp)) = victim {
                tx.execute(
                    "DELETE FROM sticker_bank WHERE scope = ?1 AND phash = ?2",
                    params![vs, vp],
                )?;
                if !vfp.is_empty() {
                    evicted_paths.push(vfp);
                }
            } else {
                // Transaction rolls back on drop; NEVER return uncommitted evicted_paths!
                return Ok(StickerIntakeOutcome {
                    inserted_or_merged: false,
                    already_active_or_rejected: false,
                    stored_new_file: false,
                    evicted_paths: Vec::new(),
                });
            }
        }

        // Insert new CANDIDATE (never INSERT OR REPLACE!)
        tx.execute(
            "INSERT INTO sticker_bank (
               scope, phash, sha256, status, file_path, platform_ref, platform_unique_id,
               media_kind, mime_type, is_animated, seen_count, distinct_senders,
               created_at, last_seen_at
             ) VALUES (?1, ?2, ?3, 'CANDIDATE', ?4, ?5, ?6, ?7, ?8, ?9, 1, 1, ?10, ?10)
             ON CONFLICT(scope, phash) DO UPDATE SET
               last_seen_at = MAX(last_seen_at, excluded.last_seen_at),
               platform_ref = COALESCE(excluded.platform_ref, platform_ref),
               platform_unique_id = COALESCE(excluded.platform_unique_id, platform_unique_id)",
            params![
                req.scope,
                req.phash,
                req.sha256,
                req.file_path,
                req.platform_ref,
                req.platform_unique_id,
                req.media_kind,
                req.mime_type,
                i64::from(req.is_animated),
                req.now_ts,
            ],
        )?;
        tx.execute(
            "INSERT OR IGNORE INTO sticker_sightings (scope, phash, event_id, actor_id, seen_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![req.scope, req.phash, req.event_id, req.actor_id, req.now_ts],
        )?;
        tx.commit()?;
        Ok(StickerIntakeOutcome {
            inserted_or_merged: true,
            already_active_or_rejected: false,
            stored_new_file: true,
            evicted_paths,
        })
    }

    pub fn latest_sticker_sighting_event_id(
        &self,
        scope_key: &str,
        phash: &str,
    ) -> Result<Option<String>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        Ok(conn
            .query_row(
                "SELECT event_id FROM sticker_sightings
                 WHERE scope = ?1 AND phash = ?2
                 ORDER BY seen_at DESC LIMIT 1",
                params![scope_key, phash],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub fn event_seq_for_event_id(
        &self,
        scope_key: &str,
        event_id: &str,
    ) -> Result<Option<i64>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        Ok(conn
            .query_row(
                "SELECT seq FROM events WHERE scope = ?1 AND event_id = ?2 LIMIT 1",
                params![scope_key, event_id],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub fn list_pending_sticker_candidates(
        &self,
        quorum_min_senders: usize,
        limit: usize,
    ) -> Result<Vec<StickerRecord>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let sql = format!(
            "SELECT {STICKER_SELECT_COLS}
             FROM sticker_bank
             WHERE status = 'CANDIDATE'
               AND distinct_senders >= ?1
               AND EXISTS (
                 SELECT 1 FROM sticker_sightings ss
                 WHERE ss.scope = sticker_bank.scope AND ss.phash = sticker_bank.phash
               )
             ORDER BY distinct_senders DESC, seen_count DESC, last_seen_at ASC
             LIMIT ?2"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt
            .query_map(
                params![quorum_min_senders.max(1) as i64, limit as i64],
                row_to_sticker,
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// CAS curation write-back: promotes `CANDIDATE -> ACTIVE` ONLY if sightings still exist
    /// (anti-recall-resurrection), or tombstones `CANDIDATE -> REJECTED` and returns disk paths to unlink.
    /// Enforces `max_active_per_scope` via LFU-Decay eviction (preserving `pinned = 1`) and caps
    /// `REJECTED` tombstones at `max_rejected_per_scope`.
    pub fn apply_sticker_curation_cas(
        &self,
        upd: &StickerCurationUpdate,
        max_active_per_scope: Option<usize>,
        max_rejected_per_scope: usize,
    ) -> Result<(bool, Vec<String>), MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let mut unlink_paths = Vec::new();

        if upd.status == StickerStatus::Rejected {
            let old_fp: Option<String> = tx
                .query_row(
                    "SELECT file_path FROM sticker_bank
                     WHERE scope = ?1 AND phash = ?2 AND status = 'CANDIDATE'",
                    params![upd.scope, upd.phash],
                    |r| r.get(0),
                )
                .optional()?;
            let changed = tx.execute(
                "UPDATE sticker_bank
                 SET status = 'REJECTED',
                     reject_reason = ?3,
                     file_path = '',
                     vibe_tags_seg = ''
                 WHERE scope = ?1 AND phash = ?2 AND status = 'CANDIDATE'",
                params![upd.scope, upd.phash, upd.reject_reason],
            )?;
            if let Some(fp) = old_fp
                && !fp.is_empty()
                && changed > 0
            {
                unlink_paths.push(fp);
            }
            tx.execute(
                "DELETE FROM memory_embeddings
                 WHERE scope = ?1 AND source_kind = 'sticker' AND source_key = ?2",
                params![upd.scope, upd.phash],
            )?;

            // Prune excess REJECTED tombstones LRU
            if max_rejected_per_scope > 0 {
                let rej_count: i64 = tx.query_row(
                    "SELECT COUNT(*) FROM sticker_bank WHERE scope = ?1 AND status = 'REJECTED'",
                    params![upd.scope],
                    |r| r.get(0),
                )?;
                if rej_count as usize > max_rejected_per_scope {
                    let excess = (rej_count as usize - max_rejected_per_scope) as i64;
                    tx.execute(
                        "DELETE FROM sticker_bank
                         WHERE sticker_id IN (
                           SELECT sticker_id FROM sticker_bank
                           WHERE scope = ?1 AND status = 'REJECTED'
                           ORDER BY last_seen_at ASC LIMIT ?2
                         )",
                        params![upd.scope, excess],
                    )?;
                }
            }
            tx.commit()?;
            return Ok((changed > 0, unlink_paths));
        }

        // ACTIVE promotion with strict CAS sighting existence guard!
        let mut forbidden = upd.forbidden_tempos.clone();
        if !forbidden.iter().any(|t| t.eq_ignore_ascii_case("somber")) {
            forbidden.push("somber".to_string());
        }
        let emotion_json = serde_json::to_string(&upd.emotion_fit)
            .unwrap_or_else(|_| "[\"playful\",\"neutral\"]".to_string());
        let forbidden_json =
            serde_json::to_string(&forbidden).unwrap_or_else(|_| "[\"somber\"]".to_string());

        let changed = tx.execute(
            "UPDATE sticker_bank
             SET status = 'ACTIVE',
                 reject_reason = NULL,
                 visual_desc = ?3,
                 ocr_text = ?4,
                 vibe_tags_seg = ?5,
                 usage_example = ?6,
                 emotion_fit_json = ?7,
                 forbidden_tempos_json = ?8
             WHERE scope = ?1 AND phash = ?2 AND status = 'CANDIDATE'
               AND EXISTS (
                 SELECT 1 FROM sticker_sightings ss
                 WHERE ss.scope = ?1 AND ss.phash = ?2
               )",
            params![
                upd.scope,
                upd.phash,
                upd.visual_desc,
                upd.ocr_text,
                upd.vibe_tags_seg,
                upd.usage_example,
                emotion_json,
                forbidden_json,
            ],
        )?;

        if changed > 0 {
            // Enforce per-group max ACTIVE cap via LFU-Decay utility eviction (preserving pinned = 1)
            if let Some(cap) = max_active_per_scope
                && cap > 0
                && upd.scope.starts_with("group/")
            {
                let mut stmt = tx.prepare(
                    "SELECT phash, file_path, seen_count, last_seen_at, feedback_score, pinned
                     FROM sticker_bank
                     WHERE scope = ?1 AND status = 'ACTIVE'",
                )?;
                let mut rows: Vec<(String, String, i64, i64, f64, bool)> = stmt
                    .query_map(params![upd.scope], |r| {
                        Ok((
                            r.get(0)?,
                            r.get(1)?,
                            r.get(2)?,
                            r.get(3)?,
                            r.get(4)?,
                            r.get::<_, i64>(5)? != 0,
                        ))
                    })?
                    .collect::<Result<Vec<_>, _>>()?;
                drop(stmt);

                if rows.len() > cap {
                    let excess = rows.len() - cap;
                    let now_ms = upd.now_ts;
                    // Never evict pinned stickers or the newly promoted sticker if alternatives exist
                    rows.retain(|(p, _, _, _, _, pinned)| !*pinned && p != &upd.phash);
                    rows.sort_by(|a, b| {
                        let ua = sticker_lfu_decay_utility(a.2, a.3, a.4, now_ms);
                        let ub = sticker_lfu_decay_utility(b.2, b.3, b.4, now_ms);
                        ua.total_cmp(&ub)
                    });
                    for (evict_phash, evict_fp, _, _, _, _) in rows.into_iter().take(excess) {
                        tx.execute(
                            "DELETE FROM sticker_bank WHERE scope = ?1 AND phash = ?2",
                            params![upd.scope, evict_phash],
                        )?;
                        tx.execute(
                            "DELETE FROM memory_embeddings
                             WHERE scope = ?1 AND source_kind = 'sticker' AND source_key = ?2",
                            params![upd.scope, evict_phash],
                        )?;
                        if !evict_fp.is_empty() {
                            unlink_paths.push(evict_fp);
                        }
                    }
                }
            }
        }

        tx.commit()?;
        if changed > 0 {
            self.wiki_dirty_notify.notify_one();
        }
        Ok((changed > 0, unlink_paths))
    }

    pub fn search_stickers_fts(
        &self,
        scopes: &[String],
        query_terms: &[String],
        created_before_ts: Option<i64>,
        limit: usize,
    ) -> Result<Vec<(StickerRecord, f64)>, MemoryError> {
        if scopes.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let Some(fts_query) = build_fts_or_query(query_terms) else {
            return Ok(Vec::new());
        };
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut results = Vec::new();
        for scope_key in scopes {
            let sql = format!(
                "SELECT {cols}, bm25(sticker_bank_fts)
                 FROM sticker_bank_fts
                 JOIN sticker_bank sb ON sb.sticker_id = sticker_bank_fts.rowid
                 WHERE sticker_bank_fts MATCH ?1
                   AND sb.scope = ?2
                   AND sb.status = 'ACTIVE'
                   AND (?3 IS NULL OR sb.created_at <= ?3)
                 ORDER BY bm25(sticker_bank_fts) ASC
                 LIMIT ?4",
                cols = STICKER_SELECT_COLS
                    .split(',')
                    .map(|c| format!("sb.{}", c.trim()))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map(
                    params![fts_query, scope_key, created_before_ts, limit as i64],
                    |r| Ok((row_to_sticker(r)?, r.get::<_, f64>(26)?)),
                )?
                .collect::<Result<Vec<_>, _>>()?;
            results.extend(rows);
        }
        results.sort_by(|a, b| a.1.total_cmp(&b.1));
        results.truncate(limit);
        Ok(results)
    }

    pub fn list_active_stickers_in_scopes(
        &self,
        scopes: &[String],
        created_before_ts: Option<i64>,
    ) -> Result<Vec<StickerRecord>, MemoryError> {
        if scopes.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for scope_key in scopes {
            let sql = format!(
                "SELECT {STICKER_SELECT_COLS}
                 FROM sticker_bank
                 WHERE scope = ?1 AND status = 'ACTIVE'
                   AND (?2 IS NULL OR created_at <= ?2)
                 ORDER BY last_seen_at DESC"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map(params![scope_key, created_before_ts], row_to_sticker)?
                .collect::<Result<Vec<_>, _>>()?;
            out.extend(rows);
        }
        Ok(out)
    }

    pub fn load_sticker_embeddings(
        &self,
        scopes: &[String],
        model_fingerprint: &str,
    ) -> Result<HashMap<(String, String), Vec<u8>>, MemoryError> {
        if scopes.is_empty() {
            return Ok(HashMap::new());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut map = HashMap::new();
        for scope_key in scopes {
            let mut stmt = conn.prepare(
                "SELECT source_key, vec_i8
                 FROM memory_embeddings
                 WHERE scope = ?1 AND source_kind = 'sticker' AND model_fingerprint = ?2",
            )?;
            let rows = stmt
                .query_map(params![scope_key, model_fingerprint], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            for (phash, vec) in rows {
                map.insert((scope_key.clone(), phash), vec);
            }
        }
        Ok(map)
    }

    pub fn list_unembedded_active_stickers(
        &self,
        model_fingerprint: &str,
        limit: usize,
    ) -> Result<Vec<PendingStickerEmbed>, MemoryError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT sb.scope, sb.phash, sb.sha256,
                    COALESCE(sb.visual_desc, ''), COALESCE(sb.ocr_text, ''),
                    COALESCE(sb.usage_example, ''), sb.vibe_tags_seg
             FROM sticker_bank sb
             WHERE sb.status = 'ACTIVE'
               AND sb.vibe_tags_seg != ''
               AND NOT EXISTS (
                 SELECT 1 FROM memory_embeddings me
                 WHERE me.scope = sb.scope
                   AND me.source_kind = 'sticker'
                   AND me.source_key = sb.phash
                   AND me.model_fingerprint = ?1
               )
             ORDER BY sb.sticker_id ASC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![model_fingerprint, limit as i64], |r| {
                let scope: String = r.get(0)?;
                let phash: String = r.get(1)?;
                let sha256: String = r.get(2)?;
                let visual: String = r.get(3)?;
                let ocr: String = r.get(4)?;
                let usage: String = r.get(5)?;
                let tags: String = r.get(6)?;
                let embed_text = format!("{visual} {ocr} {usage} {tags}").trim().to_string();
                Ok(PendingStickerEmbed {
                    scope,
                    phash,
                    sha256,
                    embed_text,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn upsert_sticker_embeddings_cas(
        &self,
        model_fingerprint: &str,
        items: &[(String, String, String, Vec<u8>)], // (scope, phash, sha256, vec_i8)
        now_ts: i64,
    ) -> Result<usize, MemoryError> {
        if items.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let mut written = 0usize;
        for (scope_key, phash, sha256, vec_i8) in items {
            let dims = vec_i8.len();
            if !(64..=1536).contains(&dims) {
                continue;
            }
            written += tx.execute(
                "INSERT OR REPLACE INTO memory_embeddings
                   (scope, source_kind, source_key, source_sha256, model_fingerprint, dims, vec_i8, updated_at)
                 SELECT ?1, 'sticker', ?2, ?3, ?4, ?5, ?6, ?7
                 WHERE EXISTS (
                   SELECT 1 FROM sticker_bank sb
                   WHERE sb.scope = ?1 AND sb.phash = ?2 AND sb.status = 'ACTIVE'
                 )",
                params![
                    scope_key,
                    phash,
                    sha256,
                    model_fingerprint,
                    dims as i64,
                    vec_i8,
                    now_ts
                ],
            )?;
        }
        tx.commit()?;
        Ok(written)
    }

    /// Records a sent sticker strictly isolated to `chat_scope` inside `sticker_scope_stats`
    /// so shared `pack/*` curated packs never bleed `last_sent_at`/`sent_count` across rooms/DMs.
    pub fn record_sticker_sent(
        &self,
        chat_scope: &str,
        sticker_scope: &str,
        phash: &str,
        now_ts: i64,
        new_platform_ref: Option<&str>,
    ) -> Result<(), MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO sticker_scope_stats (chat_scope, sticker_scope, phash, sent_count, feedback_score, last_sent_at)
             SELECT ?1, ?2, ?3, 1, 0.0, ?4
             WHERE EXISTS (SELECT 1 FROM sticker_bank WHERE scope = ?2 AND phash = ?3)
             ON CONFLICT(chat_scope, sticker_scope, phash) DO UPDATE SET
               sent_count = sent_count + 1,
               last_sent_at = MAX(last_sent_at, excluded.last_sent_at)",
            params![chat_scope, sticker_scope, phash, now_ts],
        )?;
        if sticker_scope == chat_scope {
            tx.execute(
                "UPDATE sticker_bank
                 SET sent_count = sent_count + 1,
                     last_sent_at = MAX(last_sent_at, ?3),
                     platform_ref = COALESCE(?4, platform_ref)
                 WHERE scope = ?1 AND phash = ?2",
                params![sticker_scope, phash, now_ts, new_platform_ref],
            )?;
        } else if let Some(pref) = new_platform_ref {
            // For shared `pack/*` rows, only cache bot-global platform asset handle (`platform_ref`),
            // NEVER mutate `sent_count`, `last_sent_at`, or `feedback_score` on shared rows!
            tx.execute(
                "UPDATE sticker_bank
                 SET platform_ref = COALESCE(?3, platform_ref)
                 WHERE scope = ?1 AND phash = ?2",
                params![sticker_scope, phash, pref],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Adjusts passive sticker feedback strictly per `chat_scope` inside `sticker_scope_stats`
    /// (preventing Group A users from poisoning `pack/*` scores for Group B or Owner DMs).
    pub fn adjust_sticker_feedback(
        &self,
        chat_scope: &str,
        sticker_scope: &str,
        phash: &str,
        delta: f64,
    ) -> Result<(), MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO sticker_scope_stats (chat_scope, sticker_scope, phash, sent_count, feedback_score, last_sent_at)
             SELECT ?1, ?2, ?3, 0, MIN(3.0, MAX(-2.0, ?4)), 0
             WHERE EXISTS (SELECT 1 FROM sticker_bank WHERE scope = ?2 AND phash = ?3 AND status = 'ACTIVE')
             ON CONFLICT(chat_scope, sticker_scope, phash) DO UPDATE SET
               feedback_score = MIN(3.0, MAX(-2.0, feedback_score + ?4))",
            params![chat_scope, sticker_scope, phash, delta],
        )?;
        if sticker_scope == chat_scope {
            tx.execute(
                "UPDATE sticker_bank
                 SET feedback_score = MIN(3.0, MAX(-2.0, feedback_score + ?3))
                 WHERE scope = ?1 AND phash = ?2 AND status = 'ACTIVE'",
                params![sticker_scope, phash, delta],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Loads per-chat-scope `(sent_count, feedback_score, last_sent_at)` keyed by `(sticker_scope, phash)`.
    pub fn load_sticker_scope_stats(
        &self,
        chat_scope: &str,
    ) -> Result<StickerScopeStatsMap, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT sticker_scope, phash, sent_count, feedback_score, last_sent_at
             FROM sticker_scope_stats
             WHERE chat_scope = ?1",
        )?;
        let rows = stmt
            .query_map(params![chat_scope], |r| {
                Ok((
                    (r.get::<_, String>(0)?, r.get::<_, String>(1)?),
                    (
                        r.get::<_, i64>(2)?,
                        r.get::<_, f64>(3)?,
                        r.get::<_, i64>(4)?,
                    ),
                ))
            })?
            .collect::<Result<HashMap<_, _>, _>>()?;
        Ok(rows)
    }

    /// Returns recently sent sticker phashes ONLY within `chat_scope` (no cross-room `pack/*` bleed).
    pub fn recent_sent_sticker_phashes(
        &self,
        chat_scope: &str,
        limit: usize,
    ) -> Result<Vec<(String, i64)>, MemoryError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT phash, MAX(last_sent_at) AS ts FROM (
               SELECT phash, last_sent_at FROM sticker_scope_stats
               WHERE chat_scope = ?1 AND last_sent_at > 0
               UNION ALL
               SELECT phash, last_sent_at FROM sticker_bank
               WHERE scope = ?1 AND last_sent_at > 0
             )
             GROUP BY phash
             ORDER BY ts DESC LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![chat_scope, limit as i64], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn list_curated_pack_scopes(&self) -> Result<Vec<String>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT DISTINCT scope FROM sticker_bank
             WHERE scope LIKE 'pack/%' AND status = 'ACTIVE'
             ORDER BY scope ASC",
        )?;
        let rows = stmt
            .query_map([], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Reconciles read-only curated packs (`scope LIKE 'pack/%'`) on startup, deleting removed entries
    /// and their `memory_embeddings` transactionally.
    pub fn reconcile_curated_packs(
        &self,
        desired_packs: &HashMap<String, Vec<CuratedPackUpsert>>,
        now_ts: i64,
    ) -> Result<usize, MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;

        // Delete packs that no longer exist on disk
        let existing_pack_scopes: Vec<String> = {
            let mut stmt =
                tx.prepare("SELECT DISTINCT scope FROM sticker_bank WHERE scope LIKE 'pack/%'")?;
            stmt.query_map([], |r| r.get(0))?
                .collect::<Result<Vec<_>, _>>()?
        };
        for old_scope in existing_pack_scopes {
            if !desired_packs.contains_key(&old_scope) {
                tx.execute(
                    "DELETE FROM sticker_bank WHERE scope = ?1",
                    params![old_scope],
                )?;
                tx.execute(
                    "DELETE FROM memory_embeddings WHERE scope = ?1 AND source_kind = 'sticker'",
                    params![old_scope],
                )?;
            }
        }

        let mut synced = 0usize;
        for (pack_scope, entries) in desired_packs {
            if !pack_scope.starts_with("pack/") {
                continue;
            }
            let desired_phashes: HashSet<&str> = entries.iter().map(|e| e.phash.as_str()).collect();
            let existing_phashes: Vec<String> = {
                let mut stmt = tx.prepare("SELECT phash FROM sticker_bank WHERE scope = ?1")?;
                stmt.query_map(params![pack_scope], |r| r.get(0))?
                    .collect::<Result<Vec<_>, _>>()?
            };
            for old_p in existing_phashes {
                if !desired_phashes.contains(old_p.as_str()) {
                    tx.execute(
                        "DELETE FROM sticker_bank WHERE scope = ?1 AND phash = ?2",
                        params![pack_scope, old_p],
                    )?;
                    tx.execute(
                        "DELETE FROM memory_embeddings
                         WHERE scope = ?1 AND source_kind = 'sticker' AND source_key = ?2",
                        params![pack_scope, old_p],
                    )?;
                }
            }
            for e in entries {
                let mut forbidden = e.forbidden_tempos.clone();
                if !forbidden.iter().any(|t| t.eq_ignore_ascii_case("somber")) {
                    forbidden.push("somber".to_string());
                }
                let emo_json = serde_json::to_string(&e.emotion_fit)
                    .unwrap_or_else(|_| "[\"playful\",\"neutral\"]".to_string());
                let forb_json = serde_json::to_string(&forbidden)
                    .unwrap_or_else(|_| "[\"somber\"]".to_string());
                tx.execute(
                    "INSERT INTO sticker_bank (
                       scope, phash, sha256, status, file_path, media_kind, mime_type,
                       is_animated, visual_desc, ocr_text, vibe_tags_seg, usage_example,
                       emotion_fit_json, forbidden_tempos_json, pinned, created_at, last_seen_at
                     ) VALUES (?1, ?2, ?3, 'ACTIVE', ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, 1, ?14, ?14)
                     ON CONFLICT(scope, phash) DO UPDATE SET
                       sha256 = excluded.sha256,
                       status = 'ACTIVE',
                       file_path = excluded.file_path,
                       media_kind = excluded.media_kind,
                       mime_type = excluded.mime_type,
                       is_animated = excluded.is_animated,
                       visual_desc = excluded.visual_desc,
                       ocr_text = excluded.ocr_text,
                       vibe_tags_seg = excluded.vibe_tags_seg,
                       usage_example = excluded.usage_example,
                       emotion_fit_json = excluded.emotion_fit_json,
                       forbidden_tempos_json = excluded.forbidden_tempos_json,
                       pinned = 1",
                    params![
                        pack_scope,
                        e.phash,
                        e.sha256,
                        e.file_path,
                        e.media_kind,
                        e.mime_type,
                        i64::from(e.is_animated),
                        e.visual_desc,
                        e.ocr_text,
                        e.vibe_tags_seg,
                        e.usage_example,
                        emo_json,
                        forb_json,
                        now_ts,
                    ],
                )?;
                synced += 1;
            }
        }

        tx.commit()?;
        if synced > 0 {
            self.wiki_dirty_notify.notify_one();
        }
        Ok(synced)
    }

    pub fn all_referenced_sticker_and_cache_paths(&self) -> Result<HashSet<String>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut paths = HashSet::new();
        {
            let mut stmt =
                conn.prepare("SELECT file_path FROM sticker_bank WHERE file_path != ''")?;
            for r in stmt.query_map([], |r| r.get::<_, String>(0))? {
                paths.insert(r?);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT cached_thumb_path FROM media_understanding_cache
                 WHERE cached_thumb_path IS NOT NULL AND cached_thumb_path != ''",
            )?;
            for r in stmt.query_map([], |r| r.get::<_, String>(0))? {
                paths.insert(r?);
            }
        }
        Ok(paths)
    }

    // =========================================================================
    // Scoped Image & Vision Understanding Cache (L0/L1/L2)
    // =========================================================================

    pub fn lookup_media_cache_by_unique_id(
        &self,
        scope_key: &str,
        platform_unique_id: &str,
        now_ts: i64,
    ) -> Result<Option<MediaCacheEntry>, MemoryError> {
        if platform_unique_id.trim().is_empty() {
            return Ok(None);
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let entry: Option<MediaCacheEntry> = conn
            .query_row(
                "SELECT scope, sha256, platform_unique_id, phash, mime_type,
                        summary_text, is_complex_detail, cached_thumb_path, created_at, last_hit_at
                 FROM media_understanding_cache
                 WHERE scope = ?1 AND platform_unique_id = ?2
                 LIMIT 1",
                params![scope_key, platform_unique_id],
                row_to_media_cache,
            )
            .optional()?;
        if let Some(ref e) = entry {
            let _ = conn.execute(
                "UPDATE media_understanding_cache SET last_hit_at = ?3
                 WHERE scope = ?1 AND sha256 = ?2",
                params![scope_key, e.sha256, now_ts],
            );
        }
        Ok(entry)
    }

    pub fn lookup_media_cache_by_sha256(
        &self,
        scope_key: &str,
        sha256: &str,
        now_ts: i64,
    ) -> Result<Option<MediaCacheEntry>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let entry: Option<MediaCacheEntry> = conn
            .query_row(
                "SELECT scope, sha256, platform_unique_id, phash, mime_type,
                        summary_text, is_complex_detail, cached_thumb_path, created_at, last_hit_at
                 FROM media_understanding_cache
                 WHERE scope = ?1 AND sha256 = ?2",
                params![scope_key, sha256],
                row_to_media_cache,
            )
            .optional()?;
        if entry.is_some() {
            let _ = conn.execute(
                "UPDATE media_understanding_cache SET last_hit_at = ?3
                 WHERE scope = ?1 AND sha256 = ?2",
                params![scope_key, sha256, now_ts],
            );
        }
        Ok(entry)
    }

    /// Upserts a scoped Vision understanding cache row + sighting only if `event_id` is not recalled,
    /// pruning expired / over-LRU entries and returning their thumbnail file paths to unlink.
    pub fn upsert_media_cache_if_not_recalled(
        &self,
        entry: &MediaCacheUpsert,
        event_id: &str,
        max_per_scope: usize,
        ttl_ms: i64,
        now_ts: i64,
    ) -> Result<(bool, Vec<String>), MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;

        let event_alive: bool = tx.query_row(
            "SELECT EXISTS(
               SELECT 1 FROM events
               WHERE scope = ?1 AND event_id = ?2 AND event_type = 'message' AND recalled_at IS NULL
             ) AND NOT EXISTS(
               SELECT 1 FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2
             )",
            params![entry.scope, event_id],
            |r| r.get(0),
        )?;
        if !event_alive {
            return Ok((false, Vec::new()));
        }

        let mut unlink_paths = Vec::new();
        // If this upsert replaces an existing cached thumbnail path with a new one,
        // unlink the replaced file immediately so zero zombie thumbs linger on disk!
        if let Some(ref new_tp) = entry.cached_thumb_path {
            let old_tp: Option<Option<String>> = tx
                .query_row(
                    "SELECT cached_thumb_path FROM media_understanding_cache
                     WHERE scope = ?1 AND sha256 = ?2",
                    params![entry.scope, entry.sha256],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(Some(old)) = old_tp
                && !old.is_empty()
                && &old != new_tp
            {
                unlink_paths.push(old);
            }
        }

        tx.execute(
            "INSERT INTO media_understanding_cache (
               scope, sha256, platform_unique_id, phash, mime_type, summary_text,
               is_complex_detail, cached_thumb_path, created_at, last_hit_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?9)
             ON CONFLICT(scope, sha256) DO UPDATE SET
               platform_unique_id = COALESCE(excluded.platform_unique_id, platform_unique_id),
               phash = COALESCE(excluded.phash, phash),
               summary_text = excluded.summary_text,
               is_complex_detail = excluded.is_complex_detail,
               cached_thumb_path = COALESCE(excluded.cached_thumb_path, cached_thumb_path),
               last_hit_at = excluded.last_hit_at",
            params![
                entry.scope,
                entry.sha256,
                entry.platform_unique_id,
                entry.phash,
                entry.mime_type,
                entry.summary_text,
                i64::from(entry.is_complex_detail),
                entry.cached_thumb_path,
                now_ts,
            ],
        )?;
        tx.execute(
            "INSERT OR IGNORE INTO media_cache_sightings (scope, sha256, event_id)
             VALUES (?1, ?2, ?3)",
            params![entry.scope, entry.sha256, event_id],
        )?;
        // Prune TTL-expired rows
        if ttl_ms > 0 {
            let cutoff = now_ts.saturating_sub(ttl_ms);
            let expired: Vec<(String, Option<String>)> = {
                let mut stmt = tx.prepare(
                    "SELECT sha256, cached_thumb_path FROM media_understanding_cache
                     WHERE scope = ?1 AND last_hit_at < ?2",
                )?;
                stmt.query_map(params![entry.scope, cutoff], |r| Ok((r.get(0)?, r.get(1)?)))?
                    .collect::<Result<Vec<_>, _>>()?
            };
            for (sha, tp) in expired {
                tx.execute(
                    "DELETE FROM media_understanding_cache WHERE scope = ?1 AND sha256 = ?2",
                    params![entry.scope, sha],
                )?;
                if let Some(p) = tp
                    && !p.is_empty()
                {
                    unlink_paths.push(p);
                }
            }
        }

        // Prune over-LRU rows per scope
        if max_per_scope > 0 {
            let total: i64 = tx.query_row(
                "SELECT COUNT(*) FROM media_understanding_cache WHERE scope = ?1",
                params![entry.scope],
                |r| r.get(0),
            )?;
            if total as usize > max_per_scope {
                let excess = (total as usize - max_per_scope) as i64;
                let victims: Vec<(String, Option<String>)> = {
                    let mut stmt = tx.prepare(
                        "SELECT sha256, cached_thumb_path FROM media_understanding_cache
                         WHERE scope = ?1 AND sha256 != ?2
                         ORDER BY last_hit_at ASC LIMIT ?3",
                    )?;
                    stmt.query_map(params![entry.scope, entry.sha256, excess], |r| {
                        Ok((r.get(0)?, r.get(1)?))
                    })?
                    .collect::<Result<Vec<_>, _>>()?
                };
                for (sha, tp) in victims {
                    tx.execute(
                        "DELETE FROM media_understanding_cache WHERE scope = ?1 AND sha256 = ?2",
                        params![entry.scope, sha],
                    )?;
                    if let Some(p) = tp
                        && !p.is_empty()
                    {
                        unlink_paths.push(p);
                    }
                }
            }
        }

        tx.commit()?;
        Ok((true, unlink_paths))
    }

    pub fn list_media_cache_phashes_in_scope(
        &self,
        scope_key: &str,
        limit: usize,
    ) -> Result<Vec<MediaCacheEntry>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT scope, sha256, platform_unique_id, phash, mime_type, summary_text,
                    is_complex_detail, cached_thumb_path, created_at, last_hit_at
             FROM media_understanding_cache
             WHERE scope = ?1 AND phash IS NOT NULL AND phash != ''
             ORDER BY last_hit_at DESC LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![scope_key, limit as i64], row_to_media_cache)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn bind_media_cache_sighting(
        &self,
        scope_key: &str,
        sha256: &str,
        event_id: &str,
    ) -> Result<(), MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT OR IGNORE INTO media_cache_sightings (scope, sha256, event_id)
             SELECT ?1, ?2, ?3
             WHERE EXISTS (
               SELECT 1 FROM events
               WHERE scope = ?1 AND event_id = ?3 AND event_type = 'message' AND recalled_at IS NULL
             ) AND EXISTS (
               SELECT 1 FROM media_understanding_cache WHERE scope = ?1 AND sha256 = ?2
             )",
            params![scope_key, sha256, event_id],
        )?;
        Ok(())
    }
}

fn row_to_media_cache(r: &rusqlite::Row<'_>) -> rusqlite::Result<MediaCacheEntry> {
    Ok(MediaCacheEntry {
        scope: r.get(0)?,
        sha256: r.get(1)?,
        platform_unique_id: r.get(2)?,
        phash: r.get(3)?,
        mime_type: r.get(4)?,
        summary_text: r.get(5)?,
        is_complex_detail: r.get::<_, i64>(6)? != 0,
        cached_thumb_path: r.get(7)?,
        created_at: r.get(8)?,
        last_hit_at: r.get(9)?,
    })
}

/// LFU-Decay utility score: preserves high-seen classic group memes & positively received stickers
/// while naturally retiring one-off noise when a group bank exceeds `maxStickersPerScope` (default 200).
pub fn sticker_lfu_decay_utility(
    seen_count: i64,
    last_seen_at: i64,
    feedback_score: f64,
    now_ms: i64,
) -> f64 {
    let age_days = ((now_ms - last_seen_at).max(0) as f64) / 86_400_000.0;
    let freq = (1.0 + (seen_count.max(0) as f64)).ln();
    let decay = (-age_days / 30.0).exp();
    freq * decay + 0.35 * feedback_score.clamp(-2.0, 3.0)
}

// ============================================================================
// 9. Scoped Actor Nickname / Alias History & Anti-Spoofing Collision Detection
// ============================================================================

const MAX_ALIASES_PER_ACTOR: i64 = 5;
const MAX_ALIAS_CHARS: usize = 32;

/// Mechanical warning raised when a current speaker's display name collides with a known
/// nickname/alias of a DIFFERENT member in the same scope (anti-impersonation guard).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AliasCollisionWarning {
    pub speaker_actor_id: String,
    pub speaker_name: String,
    pub colliding_actor_id: String,
    pub colliding_actor_tier: Option<String>,
}

/// Sanitizes an inbound nickname/alias before storing in `actor_aliases`:
/// - Strips control chars, Unicode bidi overrides, zero-width characters, angle brackets, and leading `#`.
/// - Truncates cleanly to 32 chars.
/// - Rejects raw `actor_id` copies, prompt-injection directives, and system-role impersonation strings.
pub fn sanitize_actor_alias(raw: &str, actor_id: &str) -> Option<String> {
    let cleaned_chars: String = raw
        .chars()
        .filter(|&c| {
            !c.is_control()
                && !matches!(
                    c,
                    '\u{200B}'..='\u{200F}'
                        | '\u{202A}'..='\u{202E}'
                        | '\u{2066}'..='\u{2069}'
                        | '\u{061C}'
                        | '\u{FEFF}'
                        | '<'
                        | '>'
                )
        })
        .collect();
    let collapsed = cleaned_chars
        .replace("<!--", "")
        .replace("-->", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let trimmed = collapsed.trim_start_matches('#').trim();
    if trimmed.is_empty() {
        return None;
    }
    let clipped: String = trimmed.chars().take(MAX_ALIAS_CHARS).collect();
    let clipped = clipped.trim().to_string();
    if clipped.is_empty() {
        return None;
    }
    let id_trim = actor_id.trim();
    if !id_trim.is_empty()
        && (clipped.eq_ignore_ascii_case(id_trim)
            || clipped
                .strip_prefix('@')
                .is_some_and(|rest| rest.eq_ignore_ascii_case(id_trim)))
    {
        return None;
    }
    let lower = clipped.to_ascii_lowercase();
    if lower.contains("system:")
        || lower.contains("assistant:")
        || crate::persona::is_persona_override_directive(&clipped)
    {
        return None;
    }
    Some(clipped)
}

fn normalize_alias(alias: &str) -> String {
    alias
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn alias_matches_query(query_lower: &str, query_nospace: &str, alias_norm: &str) -> bool {
    if alias_norm.chars().count() < 2 {
        return false;
    }
    if alias_norm.is_ascii() {
        let bytes = query_lower.as_bytes();
        let needle = alias_norm.as_bytes();
        if needle.len() > bytes.len() {
            return false;
        }
        let mut start = 0usize;
        while let Some(pos) = query_lower[start..].find(alias_norm) {
            let abs = start + pos;
            let end = abs + needle.len();
            let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
            let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return true;
            }
            start = abs + 1;
        }
        false
    } else {
        query_nospace.contains(alias_norm)
    }
}

pub(super) fn upsert_actor_alias_in_conn(
    conn: &Connection,
    scope_key: &str,
    actor_id: &str,
    raw_alias: &str,
    ts: i64,
) -> Result<bool, MemoryError> {
    if actor_id.is_empty() || actor_id == "just-martin" {
        return Ok(false);
    }
    if !(scope_key.starts_with("group/") || scope_key.starts_with("private/")) {
        return Ok(false);
    }
    let Some(clean) = sanitize_actor_alias(raw_alias, actor_id) else {
        return Ok(false);
    };
    let alias_norm = normalize_alias(&clean);
    if alias_norm.is_empty() {
        return Ok(false);
    }
    conn.execute(
        "INSERT INTO actor_aliases (scope, actor_id, alias, alias_norm, last_seen_at)
         VALUES (?1, ?2, ?3, ?4, ?5)
         ON CONFLICT(scope, actor_id, alias_norm) DO UPDATE SET
           alias = excluded.alias,
           last_seen_at = MAX(actor_aliases.last_seen_at, excluded.last_seen_at)",
        params![scope_key, actor_id, clean, alias_norm, ts],
    )?;
    conn.execute(
        "DELETE FROM actor_aliases
         WHERE scope = ?1 AND actor_id = ?2
           AND alias_norm NOT IN (
             SELECT alias_norm FROM actor_aliases
             WHERE scope = ?1 AND actor_id = ?2
             ORDER BY last_seen_at DESC
             LIMIT ?3
           )",
        params![scope_key, actor_id, MAX_ALIASES_PER_ACTOR],
    )?;
    Ok(true)
}

pub(super) fn load_actor_aliases_in_conn(
    conn: &Connection,
    scope_key: &str,
    actor_ids: &[String],
) -> Result<HashMap<String, Vec<String>>, MemoryError> {
    let mut out: HashMap<String, Vec<String>> = HashMap::new();
    if actor_ids.is_empty() {
        return Ok(out);
    }
    let mut stmt = conn.prepare(
        "SELECT alias FROM actor_aliases
         WHERE scope = ?1 AND actor_id = ?2
         ORDER BY last_seen_at DESC
         LIMIT ?3",
    )?;
    let mut seen = HashSet::new();
    for aid in actor_ids {
        if !seen.insert(aid.as_str()) {
            continue;
        }
        let aliases: Vec<String> = stmt
            .query_map(params![scope_key, aid, MAX_ALIASES_PER_ACTOR], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        if !aliases.is_empty() {
            out.insert(aid.clone(), aliases);
        }
    }
    Ok(out)
}

// ============================================================================
// 10. Read-Only Custom Static Knowledge (`data/knowledge/`) & Mounted Packs
// ============================================================================

const MAX_KNOWLEDGE_PACKS_PER_SCOPE: usize = 8;
const MAX_KNOWLEDGE_FILES_PER_DIR: usize = 64;
const MAX_KNOWLEDGE_FILE_BYTES: u64 = 256 * 1024;
const MAX_ALWAYS_KNOWLEDGE_CHARS: usize = 2_400;
const MAX_LOREBOOK_TRIGGERS: usize = 24;
const MAX_LOREBOOK_STICKY_TURNS: u8 = 4;
const MAX_LOREBOOK_EXCERPT_CHARS: usize = 600;

/// Optional lightweight YAML-like frontmatter on any `data/knowledge/**/*.md` file:
/// ```markdown
/// ---
/// triggers: [灰度, 发版, rollback]
/// secondary_triggers: [生产, prod]
/// sticky_turns: 2
/// always: false
/// ---
/// ```
/// Enables SillyTavern-style deterministic 0ms keyword triggering + short sticky persistence
/// across follow-up turns, while remaining 100% compatible with plain Markdown files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KnowledgeFrontmatter {
    pub triggers: Vec<String>,
    pub secondary_triggers: Vec<String>,
    pub sticky_turns: u8,
    pub always: bool,
}

#[derive(Debug, Clone)]
pub struct LorebookEntry {
    pub kb_scope: String,
    pub filename: String,
    pub display_filename: String,
    pub heading: String,
    pub triggers: Vec<String>,
    pub triggers_norm: Vec<String>,
    pub secondary_triggers: Vec<String>,
    pub secondary_triggers_norm: Vec<String>,
    pub sticky_turns: u8,
    pub always: bool,
    pub excerpt: String,
}

#[derive(Debug, Clone)]
pub struct LorebookMatch {
    pub key: (String, String),
    pub hit: WikiChunkHit,
    pub freshly_triggered: bool,
    pub sticky_turns: u8,
}

#[derive(Debug, Clone)]
pub struct ScopeInspectData {
    pub always_chars: usize,
    pub knowledge_chunks_by_scope: Vec<(String, usize, usize)>,
    pub lorebook_entries: Vec<LorebookEntry>,
    pub actor_aliases: Vec<(String, Vec<String>)>,
}

fn clean_frontmatter_token(raw: &str) -> Option<String> {
    let stripped = raw
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .trim()
        .to_string();
    if stripped.chars().count() < 2 {
        None
    } else {
        Some(stripped)
    }
}

fn push_inline_or_single_list(dst: &mut Vec<String>, val: &str) {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return;
    }
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    for part in inner.split([',', '，']) {
        if dst.len() >= MAX_LOREBOOK_TRIGGERS {
            break;
        }
        if let Some(tok) = clean_frontmatter_token(part)
            && !dst.iter().any(|x| x.eq_ignore_ascii_case(&tok))
        {
            dst.push(tok);
        }
    }
}

/// Parses optional leading `--- ... ---` frontmatter without external YAML dependencies.
/// Returns `(frontmatter, body_without_frontmatter)`.
pub fn parse_knowledge_frontmatter(raw: &str) -> (KnowledgeFrontmatter, &str) {
    let content = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut lines = content.split_inclusive('\n');
    let Some(first) = lines.next() else {
        return (KnowledgeFrontmatter::default(), content);
    };
    if first.trim() != "---" {
        return (KnowledgeFrontmatter::default(), content);
    }

    let mut consumed = first.len();
    let mut fm_lines: Vec<&str> = Vec::new();
    let mut closed = false;
    for (idx, line) in lines.enumerate() {
        consumed += line.len();
        if line.trim() == "---" {
            closed = true;
            break;
        }
        if idx >= 48 {
            break;
        }
        fm_lines.push(line);
    }
    if !closed {
        return (KnowledgeFrontmatter::default(), content);
    }

    let mut fm = KnowledgeFrontmatter::default();
    #[derive(Clone, Copy)]
    enum ListField {
        Triggers,
        Secondary,
    }
    let mut active_list: Option<ListField> = None;

    for raw_line in fm_lines {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(item) = trimmed.strip_prefix("- ") {
            if let Some(field) = active_list {
                let target = match field {
                    ListField::Triggers => &mut fm.triggers,
                    ListField::Secondary => &mut fm.secondary_triggers,
                };
                if target.len() < MAX_LOREBOOK_TRIGGERS
                    && let Some(tok) = clean_frontmatter_token(item)
                    && !target.iter().any(|x| x.eq_ignore_ascii_case(&tok))
                {
                    target.push(tok);
                }
            }
            continue;
        }
        active_list = None;
        let Some((k_raw, v_raw)) = trimmed.split_once(':') else {
            continue;
        };
        let key = k_raw.trim().to_ascii_lowercase();
        let val = v_raw.trim();
        match key.as_str() {
            "triggers" | "keys" | "primary_keys" | "primarykeys" => {
                if val.is_empty() {
                    active_list = Some(ListField::Triggers);
                } else {
                    push_inline_or_single_list(&mut fm.triggers, val);
                }
            }
            "secondary_triggers" | "secondarytriggers" | "secondary_keys" | "secondarykeys" => {
                if val.is_empty() {
                    active_list = Some(ListField::Secondary);
                } else {
                    push_inline_or_single_list(&mut fm.secondary_triggers, val);
                }
            }
            "sticky_turns" | "stickyturns" | "sticky" => {
                if let Ok(n) = val.parse::<u8>() {
                    fm.sticky_turns = n.min(MAX_LOREBOOK_STICKY_TURNS);
                }
            }
            "always" | "constant" => {
                fm.always = matches!(val.to_ascii_lowercase().as_str(), "true" | "yes" | "1");
            }
            _ => {}
        }
    }

    (fm, &content[consumed..])
}

fn first_markdown_heading_or_stem(body: &str, filename: &str) -> String {
    for line in body.lines() {
        let t = line.trim();
        if let Some(h) = t
            .strip_prefix("## ")
            .or_else(|| t.strip_prefix("# "))
            .or_else(|| t.strip_prefix("### "))
        {
            let clean = h.trim();
            if !clean.is_empty() {
                return clean.to_string();
            }
        }
    }
    filename
        .strip_suffix(".md")
        .or_else(|| filename.strip_suffix(".MD"))
        .unwrap_or(filename)
        .to_string()
}

fn build_lorebook_entry(
    kb_scope: &str,
    fname: &str,
    fm: &KnowledgeFrontmatter,
    body: &str,
) -> Option<LorebookEntry> {
    if fm.triggers.is_empty() && !fm.always {
        return None;
    }
    let body_trimmed = body.trim();
    if body_trimmed.is_empty() {
        return None;
    }
    let excerpt = if body_trimmed.chars().count() > MAX_LOREBOOK_EXCERPT_CHARS {
        let mut s: String = body_trimmed
            .chars()
            .take(MAX_LOREBOOK_EXCERPT_CHARS)
            .collect();
        s.push('…');
        s
    } else {
        body_trimmed.to_string()
    };
    let triggers_norm: Vec<String> = fm
        .triggers
        .iter()
        .map(|t| normalize_alias(t))
        .filter(|n| n.chars().count() >= 2)
        .collect();
    let secondary_triggers_norm: Vec<String> = fm
        .secondary_triggers
        .iter()
        .map(|t| normalize_alias(t))
        .filter(|n| n.chars().count() >= 2)
        .collect();
    if triggers_norm.is_empty() && !fm.always {
        return None;
    }
    Some(LorebookEntry {
        kb_scope: kb_scope.to_string(),
        filename: fname.to_string(),
        display_filename: display_knowledge_filename(kb_scope, fname),
        heading: first_markdown_heading_or_stem(body_trimmed, fname),
        triggers: fm.triggers.clone(),
        triggers_norm,
        secondary_triggers: fm.secondary_triggers.clone(),
        secondary_triggers_norm,
        sticky_turns: fm.sticky_turns.min(MAX_LOREBOOK_STICKY_TURNS),
        always: fm.always,
        excerpt,
    })
}

/// Validates a shared knowledge pack name (`data/knowledge/packs/<pack_name>/`).
/// Strictly forbids traversal, hidden/template leading `_` or `.`, and non-ASCII characters.
pub fn is_safe_knowledge_pack_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 48
        && !name.starts_with('_')
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

pub(super) fn collect_knowledge_scope_keys(
    active_scope: &ActiveScope,
    mounted_packs: &[String],
) -> Vec<String> {
    let mut out = Vec::with_capacity(1 + mounted_packs.len().min(MAX_KNOWLEDGE_PACKS_PER_SCOPE));
    out.push(active_scope.to_key());
    let mut seen = HashSet::new();
    for pack in mounted_packs {
        let trimmed = pack.trim();
        if is_safe_knowledge_pack_name(trimmed) && seen.insert(trimmed.to_string()) {
            out.push(format!("kb/{trimmed}"));
            if seen.len() >= MAX_KNOWLEDGE_PACKS_PER_SCOPE {
                break;
            }
        }
    }
    out
}

fn display_knowledge_filename(kb_scope: &str, filename: &str) -> String {
    if let Some(pack) = kb_scope.strip_prefix("kb/") {
        format!("knowledge/packs/{pack}/{filename}")
    } else {
        format!("knowledge/{filename}")
    }
}

fn knowledge_dir_for_active_scope(knowledge_root: &Path, active_scope: &ActiveScope) -> PathBuf {
    match active_scope {
        ActiveScope::Group { platform, id } => {
            knowledge_root.join("groups").join(platform).join(id)
        }
        ActiveScope::Private { platform, id } => {
            knowledge_root.join("private").join(platform).join(id)
        }
    }
}

#[derive(Debug, Clone)]
pub struct PendingKnowledgeEmbed {
    pub scope: String,
    pub chunk_hash: String,
    pub embed_text: String,
}

#[derive(Debug, Clone)]
pub(super) struct KnowledgeLexicalRow {
    pub(super) scope: String,
    pub(super) display_filename: String,
    pub(super) heading: String,
    pub(super) raw_excerpt: String,
    pub(super) chunk_hash: String,
    pub(super) section_prior: f64,
    pub(super) bm25_abs: f64,
}

#[derive(Debug, Clone)]
pub(super) struct KnowledgeSemanticRow {
    pub(super) scope: String,
    pub(super) display_filename: String,
    pub(super) heading: String,
    pub(super) raw_excerpt: String,
    pub(super) chunk_hash: String,
    pub(super) section_prior: f64,
    pub(super) vec_i8: Vec<u8>,
}

pub(super) fn query_knowledge_lexical_in_conn(
    conn: &Connection,
    fts_expr: &str,
    kb_scopes: &[String],
    limit_per_scope: usize,
) -> Result<Vec<KnowledgeLexicalRow>, MemoryError> {
    if fts_expr.is_empty() || kb_scopes.is_empty() || limit_per_scope == 0 {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare(
        "SELECT kc.scope, kc.filename, kc.heading, kc.raw_excerpt, kc.chunk_hash, kc.section_prior, bm25(knowledge_chunks_fts)
         FROM knowledge_chunks_fts fts
         JOIN knowledge_chunks kc ON kc.chunk_id = fts.rowid
         WHERE knowledge_chunks_fts MATCH ?1
           AND kc.scope = ?2
         ORDER BY bm25(knowledge_chunks_fts)
         LIMIT ?3",
    )?;
    let mut out = Vec::new();
    for kb_scope in kb_scopes {
        let rows = stmt.query_map(params![fts_expr, kb_scope, limit_per_scope as i64], |r| {
            let scope_k: String = r.get(0)?;
            let filename: String = r.get(1)?;
            let heading: String = r.get(2)?;
            let raw_excerpt: String = r.get(3)?;
            let chunk_hash: String = r.get(4)?;
            let section_prior: f64 = r.get(5)?;
            let bm25_raw: f64 = r.get(6)?;
            Ok(KnowledgeLexicalRow {
                display_filename: display_knowledge_filename(&scope_k, &filename),
                scope: scope_k,
                heading,
                raw_excerpt,
                chunk_hash,
                section_prior,
                bm25_abs: bm25_raw.abs(),
            })
        })?;
        for r in rows {
            out.push(r?);
        }
    }
    Ok(out)
}

pub(super) fn query_knowledge_semantic_in_conn(
    conn: &Connection,
    kb_scopes: &[String],
    model_fingerprint: &str,
) -> Result<Vec<KnowledgeSemanticRow>, MemoryError> {
    if kb_scopes.is_empty() || model_fingerprint.is_empty() {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare(
        "SELECT kc.scope, kc.filename, kc.heading, kc.raw_excerpt, kc.chunk_hash, kc.section_prior, me.vec_i8
         FROM memory_embeddings me
         JOIN knowledge_chunks kc
           ON kc.scope = me.scope AND kc.chunk_hash = me.source_key
         WHERE me.source_kind = 'knowledge'
           AND me.scope = ?1
           AND me.model_fingerprint = ?2",
    )?;
    let mut out = Vec::new();
    for kb_scope in kb_scopes {
        let rows = stmt.query_map(params![kb_scope, model_fingerprint], |r| {
            let scope_k: String = r.get(0)?;
            let filename: String = r.get(1)?;
            let heading: String = r.get(2)?;
            let raw_excerpt: String = r.get(3)?;
            let chunk_hash: String = r.get(4)?;
            let section_prior: f64 = r.get(5)?;
            let vec_i8: Vec<u8> = r.get(6)?;
            Ok(KnowledgeSemanticRow {
                display_filename: display_knowledge_filename(&scope_k, &filename),
                scope: scope_k,
                heading,
                raw_excerpt,
                chunk_hash,
                section_prior,
                vec_i8,
            })
        })?;
        for r in rows {
            out.push(r?);
        }
    }
    Ok(out)
}

struct ScannedKnowledgeDir {
    kb_scope: String,
    files: Vec<(String, PathBuf, SystemTime)>,
    always_path: Option<PathBuf>,
}

impl ScopedMemoryStore {
    /// Records an actor nickname/alias inside `scope` (bounded to latest 5 sanitized aliases per actor).
    /// Used automatically on inbound messages AND by adapters for secondary aliases (QQ `nickname`, TG `@username`).
    pub fn record_actor_alias(
        &self,
        scope: &ActiveScope,
        actor_id: &str,
        raw_alias: &str,
        ts: i64,
    ) -> Result<bool, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        upsert_actor_alias_in_conn(&conn, &scope.to_key(), actor_id, raw_alias, ts)
    }

    /// Loads up to 5 recent aliases per `actor_id` strictly within `scope`.
    pub fn load_actor_aliases(
        &self,
        scope: &ActiveScope,
        actor_ids: &[String],
    ) -> Result<HashMap<String, Vec<String>>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        load_actor_aliases_in_conn(&conn, &scope.to_key(), actor_ids)
    }

    /// Resolves third-person member references in `query_text` against all recorded `actor_aliases`
    /// within the SAME scope (strict IFC). Requires alias length >= 2 chars (and word boundaries
    /// for pure ASCII aliases) to avoid false matches. Returns `(actor_id, matched_alias)` ordered
    /// by longest alias match then recency.
    pub fn resolve_mentioned_actors_by_alias(
        &self,
        scope: &ActiveScope,
        query_text: &str,
        exclude_actor_ids: &[String],
        limit: usize,
    ) -> Result<Vec<(String, String)>, MemoryError> {
        if limit == 0 || query_text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let query_lower = query_text.to_lowercase();
        let query_nospace = normalize_alias(query_text);
        let excluded: HashSet<&str> = exclude_actor_ids.iter().map(String::as_str).collect();

        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT actor_id, alias, alias_norm, last_seen_at
             FROM actor_aliases
             WHERE scope = ?1
             ORDER BY LENGTH(alias_norm) DESC, last_seen_at DESC",
        )?;
        let rows: Vec<(String, String, String, i64)> = stmt
            .query_map(params![scope.to_key()], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut out = Vec::new();
        let mut seen_actors: HashSet<String> = HashSet::new();
        for (actor_id, alias, alias_norm, _last_seen) in rows {
            if excluded.contains(actor_id.as_str()) || seen_actors.contains(&actor_id) {
                continue;
            }
            if alias_matches_query(&query_lower, &query_nospace, &alias_norm) {
                seen_actors.insert(actor_id.clone());
                out.push((actor_id, alias));
                if out.len() >= limit {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Detects nickname impersonation / spoofing within the same scope:
    /// checks if any active speaker's current display name matches a known alias of a DIFFERENT
    /// member in the same scope, returning deterministic collision warnings with the other member's
    /// immutable `actor_id` and latest observed `trust_tier`.
    pub fn detect_alias_collisions(
        &self,
        scope: &ActiveScope,
        speakers: &[(String, String)],
    ) -> Result<Vec<AliasCollisionWarning>, MemoryError> {
        if speakers.is_empty() {
            return Ok(Vec::new());
        }
        let scope_key = scope.to_key();
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut alias_stmt = conn.prepare(
            "SELECT actor_id FROM actor_aliases
             WHERE scope = ?1 AND alias_norm = ?2 AND actor_id != ?3
             ORDER BY last_seen_at DESC
             LIMIT 2",
        )?;
        let mut tier_stmt = conn.prepare(
            "SELECT trust_tier FROM events
             WHERE scope = ?1 AND actor_id = ?2 AND event_type = 'message'
             ORDER BY seq DESC
             LIMIT 1",
        )?;

        let mut warnings = Vec::new();
        let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
        for (speaker_id, speaker_name) in speakers {
            let Some(clean) = sanitize_actor_alias(speaker_name, speaker_id) else {
                continue;
            };
            let norm = normalize_alias(&clean);
            if norm.chars().count() < 2 {
                continue;
            }
            let colliding_ids: Vec<String> = alias_stmt
                .query_map(params![scope_key, norm, speaker_id], |r| r.get(0))?
                .collect::<Result<Vec<_>, _>>()?;
            for other_id in colliding_ids {
                if !seen_pairs.insert((speaker_id.clone(), other_id.clone())) {
                    continue;
                }
                let tier: Option<String> = tier_stmt
                    .query_row(params![scope_key, other_id], |r| r.get(0))
                    .optional()?;
                warnings.push(AliasCollisionWarning {
                    speaker_actor_id: speaker_id.clone(),
                    speaker_name: clean.clone(),
                    colliding_actor_id: other_id,
                    colliding_actor_tier: tier,
                });
            }
        }
        Ok(warnings)
    }

    /// Hot-reloads read-only static Markdown knowledge under `data/knowledge/` for `active_scope`
    /// plus any opt-in mounted shared packs (`data/knowledge/packs/<pack>/`):
    /// - Strictly confined under `canonicalize(self.knowledge_root)` (rejects symlink escapes).
    /// - Returns bounded `ALWAYS.md` content (<= 2400 chars) for Zone 2 injection.
    /// - Syncs all other `*.md` files into `knowledge_chunks` + `knowledge_chunks_fts` with
    ///   `mtime` caching and diff-GC on `memory_embeddings(source_kind = 'knowledge')`.
    /// - NEVER writes to `data/knowledge/` and is NEVER mutated by Dreaming.
    pub fn sync_knowledge_for_scope(
        &self,
        active_scope: &ActiveScope,
        mounted_packs: &[String],
    ) -> Result<String, MemoryError> {
        let mut targets: Vec<(String, PathBuf)> = Vec::new();
        targets.push((
            active_scope.to_key(),
            knowledge_dir_for_active_scope(&self.knowledge_root, active_scope),
        ));
        let mut seen_packs = HashSet::new();
        for pack in mounted_packs {
            let trimmed = pack.trim();
            if is_safe_knowledge_pack_name(trimmed) && seen_packs.insert(trimmed.to_string()) {
                targets.push((
                    format!("kb/{trimmed}"),
                    self.knowledge_root.join("packs").join(trimmed),
                ));
                if seen_packs.len() >= MAX_KNOWLEDGE_PACKS_PER_SCOPE {
                    break;
                }
            }
        }

        let canon_root = match fs::canonicalize(&self.knowledge_root) {
            Ok(p) => p,
            Err(_) => {
                // Root doesn't exist: clean up any lingering rows if directories were removed at runtime
                let scope_keys: Vec<String> = targets.iter().map(|(k, _)| k.clone()).collect();
                self.purge_missing_knowledge_scopes(&scope_keys)?;
                return Ok(String::new());
            }
        };

        // Phase 1: Disk scan (NO locks held)
        let mut scanned: Vec<ScannedKnowledgeDir> = Vec::with_capacity(targets.len());
        let mut missing_scopes: Vec<String> = Vec::new();
        for (kb_scope, dir_path) in targets {
            if !dir_path.exists() {
                missing_scopes.push(kb_scope);
                continue;
            }
            let Ok(canon_dir) = fs::canonicalize(&dir_path) else {
                missing_scopes.push(kb_scope);
                continue;
            };
            if !canon_dir.starts_with(&canon_root) || !canon_dir.is_dir() {
                tracing::warn!(
                    scope = %kb_scope,
                    dir = %dir_path.display(),
                    "knowledge directory escaped knowledge_root confinement; skipping"
                );
                missing_scopes.push(kb_scope);
                continue;
            }
            let mut entries: Vec<(String, PathBuf, SystemTime)> = Vec::new();
            let mut always_path: Option<PathBuf> = None;
            if let Ok(rd) = fs::read_dir(&canon_dir) {
                for ent in rd.flatten() {
                    let fname = ent.file_name().to_string_lossy().to_string();
                    if fname.starts_with('_') || fname.starts_with('.') {
                        continue;
                    }
                    if !fname.to_ascii_lowercase().ends_with(".md") {
                        continue;
                    }
                    let Ok(canon_file) = fs::canonicalize(ent.path()) else {
                        continue;
                    };
                    if !canon_file.starts_with(&canon_dir) || !canon_file.is_file() {
                        tracing::warn!(
                            scope = %kb_scope,
                            file = %ent.path().display(),
                            "knowledge markdown file escaped directory confinement; skipping"
                        );
                        continue;
                    }
                    let Ok(meta) = fs::metadata(&canon_file) else {
                        continue;
                    };
                    if meta.len() > MAX_KNOWLEDGE_FILE_BYTES {
                        tracing::warn!(
                            scope = %kb_scope,
                            file = %fname,
                            bytes = meta.len(),
                            "knowledge markdown file exceeds 256 KiB cap; skipping"
                        );
                        continue;
                    }
                    if fname.eq_ignore_ascii_case("ALWAYS.md") {
                        always_path = Some(canon_file);
                    } else {
                        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                        entries.push((fname, canon_file, mtime));
                    }
                }
            }
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            entries.truncate(MAX_KNOWLEDGE_FILES_PER_DIR);
            scanned.push(ScannedKnowledgeDir {
                kb_scope,
                files: entries,
                always_path,
            });
        }

        // Collect bounded ALWAYS.md content across scope + mounted packs
        let mut always_parts: Vec<String> = Vec::new();
        for dir in &scanned {
            if let Some(ap) = &dir.always_path
                && let Ok(raw) = fs::read_to_string(ap)
            {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    if let Some(pack) = dir.kb_scope.strip_prefix("kb/") {
                        always_parts.push(format!("#### Pack: {pack}\n{trimmed}"));
                    } else {
                        always_parts.push(trimmed.to_string());
                    }
                }
            }
        }

        // Phase 2: Fast dirty detection (never holds `conn` while requesting `disk_io_lock`)
        if !missing_scopes.is_empty() {
            self.purge_missing_knowledge_scopes(&missing_scopes)?;
        }

        let mut dirty_dirs: Vec<&ScannedKnowledgeDir> = Vec::new();
        {
            let cache = self
                .knowledge_mtime_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let lore_cache = self
                .lorebook_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let db_files_map: HashMap<String, HashSet<String>> = {
                let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
                let mut map = HashMap::new();
                let mut stmt = conn
                    .prepare("SELECT DISTINCT filename FROM knowledge_chunks WHERE scope = ?1")?;
                for dir in &scanned {
                    let set: HashSet<String> = stmt
                        .query_map(params![dir.kb_scope], |r| r.get(0))?
                        .collect::<Result<HashSet<_>, _>>()?;
                    map.insert(dir.kb_scope.clone(), set);
                }
                map
            };
            for dir in &scanned {
                let db_set = db_files_map.get(&dir.kb_scope);
                let lore_always_names: HashSet<&str> = lore_cache
                    .get(&dir.kb_scope)
                    .map(|entries| {
                        entries
                            .iter()
                            .filter(|e| e.always)
                            .map(|e| e.filename.as_str())
                            .collect()
                    })
                    .unwrap_or_default();
                let disk_names: HashSet<&str> =
                    dir.files.iter().map(|(name, _, _)| name.as_str()).collect();
                let has_deleted = db_set.is_some_and(|s| {
                    s.iter()
                        .any(|existing| !disk_names.contains(existing.as_str()))
                }) || lore_cache.get(&dir.kb_scope).is_some_and(|entries| {
                    entries
                        .iter()
                        .any(|e| !disk_names.contains(e.filename.as_str()))
                });
                let has_added_or_modified = dir.files.iter().any(|(name, path, mtime)| {
                    let tracked = db_set.is_some_and(|s| s.contains(name))
                        || lore_always_names.contains(name.as_str());
                    !tracked || cache.get(path).copied() != Some(*mtime)
                });
                if has_deleted || has_added_or_modified {
                    dirty_dirs.push(dir);
                }
            }
        }

        if !dirty_dirs.is_empty() {
            // Phase 3: Re-index dirty scopes under strict `disk_io_lock -> conn` lock order
            let _disk_guard = self.disk_io_lock.lock().unwrap_or_else(|e| e.into_inner());
            let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            let tx = conn.transaction()?;
            let mut updated_mtimes: Vec<(PathBuf, SystemTime)> = Vec::new();
            let mut updated_lore: Vec<(String, Vec<LorebookEntry>)> = Vec::new();
            let mut mutated_any = false;

            for dir in dirty_dirs {
                let existing_file_shas: HashMap<String, String> = {
                    let mut stmt = tx.prepare(
                        "SELECT DISTINCT filename, source_sha256
                         FROM knowledge_chunks WHERE scope = ?1",
                    )?;
                    stmt.query_map(params![dir.kb_scope], |r| {
                        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                    })?
                    .collect::<Result<HashMap<_, _>, _>>()?
                };

                let disk_names: HashSet<&str> =
                    dir.files.iter().map(|(name, _, _)| name.as_str()).collect();
                for existing_fname in existing_file_shas.keys() {
                    if !disk_names.contains(existing_fname.as_str()) {
                        tx.execute(
                            "DELETE FROM knowledge_chunks WHERE scope = ?1 AND filename = ?2",
                            params![dir.kb_scope, existing_fname],
                        )?;
                        mutated_any = true;
                    }
                }

                let mut scope_lore_entries: Vec<LorebookEntry> = Vec::new();
                for (fname, canon_path, mtime) in &dir.files {
                    let Ok(content) = fs::read_to_string(canon_path) else {
                        continue;
                    };
                    let (fm, body) = parse_knowledge_frontmatter(&content);
                    if let Some(entry) = build_lorebook_entry(&dir.kb_scope, fname, &fm, body) {
                        scope_lore_entries.push(entry);
                    }
                    // Files marked `always: true` live in Zone 2 (`### Custom Knowledge`), not `knowledge_chunks`.
                    if fm.always {
                        if existing_file_shas.contains_key(fname) {
                            tx.execute(
                                "DELETE FROM knowledge_chunks WHERE scope = ?1 AND filename = ?2",
                                params![dir.kb_scope, fname],
                            )?;
                            mutated_any = true;
                        }
                        updated_mtimes.push((canon_path.clone(), *mtime));
                        continue;
                    }
                    let new_sha = sha256_hex(&content);
                    if existing_file_shas.get(fname).map(String::as_str) == Some(new_sha.as_str()) {
                        updated_mtimes.push((canon_path.clone(), *mtime));
                        continue;
                    }
                    tx.execute(
                        "DELETE FROM knowledge_chunks WHERE scope = ?1 AND filename = ?2",
                        params![dir.kb_scope, fname],
                    )?;
                    let drafts = split_markdown_chunks_for_file(WikiFilename::Lore, body);
                    for draft in drafts {
                        let chunk_hash = sha256_hex(&format!(
                            "kb\0{}\0{}\0{}\0{}",
                            dir.kb_scope, fname, draft.heading, draft.raw_excerpt
                        ));
                        let seg =
                            self.segment_text(&format!("{} {}", draft.heading, draft.raw_excerpt));
                        let section_prior = (draft.section_prior * 1.05).min(1.25);
                        tx.execute(
                            "INSERT INTO knowledge_chunks
                               (scope, filename, heading, raw_excerpt, text_segmented, source_sha256, chunk_hash, section_prior)
                             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                            params![
                                dir.kb_scope,
                                fname,
                                draft.heading,
                                draft.raw_excerpt,
                                seg,
                                new_sha,
                                chunk_hash,
                                section_prior,
                            ],
                        )?;
                    }
                    updated_mtimes.push((canon_path.clone(), *mtime));
                    mutated_any = true;
                }
                updated_lore.push((dir.kb_scope.clone(), scope_lore_entries));

                // Diff-GC orphaned embeddings for this knowledge scope atomically in the same transaction
                tx.execute(
                    "DELETE FROM memory_embeddings
                     WHERE scope = ?1 AND source_kind = 'knowledge'
                       AND NOT EXISTS (
                         SELECT 1 FROM knowledge_chunks kc
                         WHERE kc.scope = ?1 AND kc.chunk_hash = memory_embeddings.source_key
                       )",
                    params![dir.kb_scope],
                )?;
            }
            tx.commit()?;
            drop(conn);

            if !updated_mtimes.is_empty() {
                let mut cache = self
                    .knowledge_mtime_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for (p, mt) in updated_mtimes {
                    cache.insert(p, mt);
                }
            }
            if !updated_lore.is_empty() {
                let mut lore_cache = self
                    .lorebook_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for (k, entries) in updated_lore {
                    lore_cache.insert(k, entries);
                }
            }
            if mutated_any {
                self.wiki_dirty_notify.notify_one();
            }
        }

        // Append any frontmatter `always: true` knowledge entries from `lorebook_cache` into Zone 2
        {
            let lore_cache = self
                .lorebook_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for dir in &scanned {
                if let Some(entries) = lore_cache.get(&dir.kb_scope) {
                    for e in entries {
                        if e.always && !e.excerpt.is_empty() {
                            if let Some(pack) = dir.kb_scope.strip_prefix("kb/") {
                                always_parts.push(format!(
                                    "#### Pack: {pack} ({})\n{}",
                                    e.filename, e.excerpt
                                ));
                            } else {
                                always_parts.push(e.excerpt.clone());
                            }
                        }
                    }
                }
            }
        }

        let always_combined = if always_parts.is_empty() {
            String::new()
        } else {
            let joined = always_parts.join("\n\n");
            if joined.chars().count() > MAX_ALWAYS_KNOWLEDGE_CHARS {
                let mut clipped: String = joined.chars().take(MAX_ALWAYS_KNOWLEDGE_CHARS).collect();
                clipped.push_str("\n…");
                clipped
            } else {
                joined
            }
        };
        Ok(always_combined)
    }

    /// Deterministically matches Lorebook frontmatter entries (`triggers` + optional `secondary_triggers`)
    /// and resolves any currently active sticky entries `(kb_scope, filename)` against live disk state.
    /// Freshly triggered entries take priority over sticky entries; deleted/unmounted entries vanish immediately.
    pub fn match_lorebook_entries(
        &self,
        active_scope: &ActiveScope,
        mounted_packs: &[String],
        query_text: &str,
        active_sticky_keys: &[(String, String)],
        limit: usize,
    ) -> Vec<LorebookMatch> {
        if limit == 0 {
            return Vec::new();
        }
        let kb_scopes = collect_knowledge_scope_keys(active_scope, mounted_packs);
        let query_lower = query_text.to_lowercase();
        let query_nospace = normalize_alias(query_text);
        let sticky_set: HashSet<(&str, &str)> = active_sticky_keys
            .iter()
            .map(|(s, f)| (s.as_str(), f.as_str()))
            .collect();

        let lore_cache = self
            .lorebook_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut fresh: Vec<LorebookMatch> = Vec::new();
        let mut sticky: Vec<LorebookMatch> = Vec::new();
        let mut seen_keys: HashSet<(String, String)> = HashSet::new();

        for kb_scope in &kb_scopes {
            let Some(entries) = lore_cache.get(kb_scope) else {
                continue;
            };
            for entry in entries {
                if entry.always || entry.triggers_norm.is_empty() {
                    continue;
                }
                let primary_hit = !query_nospace.is_empty()
                    && entry
                        .triggers_norm
                        .iter()
                        .any(|t| alias_matches_query(&query_lower, &query_nospace, t));
                let secondary_ok = entry.secondary_triggers_norm.is_empty()
                    || entry
                        .secondary_triggers_norm
                        .iter()
                        .any(|t| alias_matches_query(&query_lower, &query_nospace, t));
                let key = (entry.kb_scope.clone(), entry.filename.clone());
                if primary_hit && secondary_ok {
                    if seen_keys.insert(key.clone()) {
                        fresh.push(LorebookMatch {
                            key,
                            hit: WikiChunkHit {
                                filename: entry.display_filename.clone(),
                                heading: entry.heading.clone(),
                                excerpt: entry.excerpt.clone(),
                            },
                            freshly_triggered: true,
                            sticky_turns: entry.sticky_turns,
                        });
                    }
                } else if sticky_set.contains(&(entry.kb_scope.as_str(), entry.filename.as_str()))
                    && seen_keys.insert(key.clone())
                {
                    sticky.push(LorebookMatch {
                        key,
                        hit: WikiChunkHit {
                            filename: entry.display_filename.clone(),
                            heading: entry.heading.clone(),
                            excerpt: entry.excerpt.clone(),
                        },
                        freshly_triggered: false,
                        sticky_turns: entry.sticky_turns,
                    });
                }
            }
        }

        fresh.extend(sticky);
        fresh.truncate(limit);
        fresh
    }

    /// Inspects live knowledge sync status, Lorebook trigger files, and tracked `actor_aliases`
    /// for CLI diagnostics (`just-martin scope inspect <scope>`).
    pub fn inspect_scope_knowledge_and_aliases(
        &self,
        active_scope: &ActiveScope,
        mounted_packs: &[String],
    ) -> Result<ScopeInspectData, MemoryError> {
        let always = self.sync_knowledge_for_scope(active_scope, mounted_packs)?;
        let kb_scopes = collect_knowledge_scope_keys(active_scope, mounted_packs);

        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut chunks_by_scope = Vec::new();
        for ks in &kb_scopes {
            let chunk_cnt: i64 = conn.query_row(
                "SELECT COUNT(*) FROM knowledge_chunks WHERE scope = ?1",
                params![ks],
                |r| r.get(0),
            )?;
            let emb_cnt: i64 = conn.query_row(
                "SELECT COUNT(*) FROM memory_embeddings WHERE scope = ?1 AND source_kind = 'knowledge'",
                params![ks],
                |r| r.get(0),
            )?;
            chunks_by_scope.push((
                ks.clone(),
                chunk_cnt.max(0) as usize,
                emb_cnt.max(0) as usize,
            ));
        }

        let mut alias_stmt = conn.prepare(
            "SELECT actor_id, alias FROM actor_aliases
             WHERE scope = ?1
             ORDER BY last_seen_at DESC
             LIMIT 100",
        )?;
        let raw_aliases: Vec<(String, String)> = alias_stmt
            .query_map(params![active_scope.to_key()], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        drop(alias_stmt);
        drop(conn);

        let mut actor_order: Vec<String> = Vec::new();
        let mut alias_map: HashMap<String, Vec<String>> = HashMap::new();
        for (aid, alias) in raw_aliases {
            if !alias_map.contains_key(&aid) {
                actor_order.push(aid.clone());
            }
            alias_map.entry(aid).or_default().push(alias);
        }
        let actor_aliases: Vec<(String, Vec<String>)> = actor_order
            .into_iter()
            .take(20)
            .filter_map(|aid| alias_map.remove(&aid).map(|v| (aid, v)))
            .collect();

        let lorebook_entries: Vec<LorebookEntry> = {
            let lore_cache = self
                .lorebook_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            kb_scopes
                .iter()
                .filter_map(|ks| lore_cache.get(ks))
                .flatten()
                .cloned()
                .collect()
        };

        Ok(ScopeInspectData {
            always_chars: always.chars().count(),
            knowledge_chunks_by_scope: chunks_by_scope,
            lorebook_entries,
            actor_aliases,
        })
    }

    /// Lists distinct `group/*` and `private/*` scope keys seen across SQLite events, aliases, and knowledge chunks.
    pub fn list_known_scopes(&self) -> Result<Vec<String>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT DISTINCT scope FROM events WHERE scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'
             UNION
             SELECT DISTINCT scope FROM actor_aliases
             UNION
             SELECT DISTINCT scope FROM knowledge_chunks WHERE scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'
             ORDER BY scope ASC",
        )?;
        let scopes = stmt
            .query_map([], |r| r.get(0))?
            .collect::<Result<Vec<String>, _>>()?;
        Ok(scopes)
    }

    fn purge_missing_knowledge_scopes(&self, scopes: &[String]) -> Result<(), MemoryError> {
        if scopes.is_empty() {
            return Ok(());
        }
        {
            let mut lore_cache = self
                .lorebook_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for s in scopes {
                lore_cache.remove(s);
            }
        }
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut needs_purge = Vec::new();
        for s in scopes {
            let exists: i64 = conn
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM knowledge_chunks WHERE scope = ?1)",
                    params![s],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            if exists != 0 {
                needs_purge.push(s.as_str());
            }
        }
        if needs_purge.is_empty() {
            return Ok(());
        }
        let tx = conn.transaction()?;
        for s in needs_purge {
            tx.execute("DELETE FROM knowledge_chunks WHERE scope = ?1", params![s])?;
            tx.execute(
                "DELETE FROM memory_embeddings WHERE scope = ?1 AND source_kind = 'knowledge'",
                params![s],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Lists up to `limit` distinct `(scope, chunk_hash)` entries in `knowledge_chunks` missing a
    /// `memory_embeddings(source_kind = 'knowledge')` vector for `model_fingerprint`.
    pub fn list_unembedded_knowledge_chunks(
        &self,
        model_fingerprint: &str,
        limit: usize,
    ) -> Result<Vec<PendingKnowledgeEmbed>, MemoryError> {
        if limit == 0 || model_fingerprint.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT kc.scope, kc.chunk_hash, kc.heading, kc.raw_excerpt
             FROM knowledge_chunks kc
             WHERE kc.chunk_hash != ''
               AND NOT EXISTS (
                 SELECT 1 FROM memory_embeddings me
                 WHERE me.scope = kc.scope
                   AND me.source_kind = 'knowledge'
                   AND me.source_key = kc.chunk_hash
                   AND me.model_fingerprint = ?1
               )
             GROUP BY kc.scope, kc.chunk_hash
             ORDER BY kc.chunk_id ASC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![model_fingerprint, limit as i64], |r| {
                let scope: String = r.get(0)?;
                let chunk_hash: String = r.get(1)?;
                let heading: String = r.get(2)?;
                let raw_excerpt: String = r.get(3)?;
                Ok(PendingKnowledgeEmbed {
                    scope,
                    chunk_hash,
                    embed_text: format_wiki_embed_text(&heading, &raw_excerpt),
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// CAS-guarded upsert of `knowledge_chunks` embeddings (`source_kind = 'knowledge'`).
    pub fn upsert_knowledge_embeddings_cas(
        &self,
        model_fingerprint: &str,
        items: &[(String, String, Vec<u8>)],
        now_ts: i64,
    ) -> Result<usize, MemoryError> {
        if items.is_empty() || model_fingerprint.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let mut written = 0usize;
        for (scope_key, chunk_hash, vec_i8) in items {
            let dims = vec_i8.len();
            if !(crate::memory::embedding::MIN_EMBED_DIMS
                ..=crate::memory::embedding::MAX_EMBED_DIMS)
                .contains(&dims)
            {
                continue;
            }
            let current_source_sha: Option<String> = tx
                .query_row(
                    "SELECT source_sha256 FROM knowledge_chunks
                     WHERE scope = ?1 AND chunk_hash = ?2
                     LIMIT 1",
                    params![scope_key, chunk_hash],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(source_sha) = current_source_sha else {
                continue;
            };
            tx.execute(
                "INSERT INTO memory_embeddings
                   (scope, source_kind, source_key, source_sha256, model_fingerprint, dims, vec_i8, updated_at)
                 VALUES (?1, 'knowledge', ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(scope, source_kind, source_key) DO UPDATE SET
                   source_sha256 = excluded.source_sha256,
                   model_fingerprint = excluded.model_fingerprint,
                   dims = excluded.dims,
                   vec_i8 = excluded.vec_i8,
                   updated_at = excluded.updated_at",
                params![
                    scope_key,
                    chunk_hash,
                    source_sha,
                    model_fingerprint,
                    dims as i64,
                    vec_i8,
                    now_ts,
                ],
            )?;
            written += 1;
        }
        tx.commit()?;
        Ok(written)
    }
}
