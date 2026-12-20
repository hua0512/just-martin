//! Group-scoped & curated-pack sticker bank, sightings, FTS5 search, and LFU-Decay eviction.

use crate::memory::store::{MemoryError, ScopedMemoryStore};
use crate::memory::v2_store::build_fts_or_query;
use rusqlite::{OptionalExtension, params};
use std::collections::{HashMap, HashSet};

/// Per-chat-scope sticker stats map keyed by `(sticker_scope, phash)` -> `(sent_count, feedback_score, last_sent_at)`.
pub type StickerScopeStatsMap = HashMap<(String, String), (i64, f64, i64)>;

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

impl ScopedMemoryStore {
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

    pub fn all_sticker_sighting_event_ids(
        &self,
        scope_key: &str,
        phash: &str,
    ) -> Result<Vec<String>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT event_id FROM sticker_sightings
             WHERE scope = ?1 AND phash = ?2
             ORDER BY seen_at DESC",
        )?;
        let rows = stmt
            .query_map(params![scope_key, phash], |r| r.get(0))?
            .collect::<Result<Vec<String>, _>>()?;
        Ok(rows)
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
    /// When `new_media_kind` is supplied (e.g. Telegram `sendSticker -> sendPhoto` fallback),
    /// synchronizes `sticker_bank.media_kind` with `new_platform_ref` to prevent permanent 400 loops.
    pub fn record_sticker_sent(
        &self,
        chat_scope: &str,
        sticker_scope: &str,
        phash: &str,
        now_ts: i64,
        new_platform_ref: Option<&str>,
        new_media_kind: Option<&str>,
    ) -> Result<(), MemoryError> {
        let valid_kind = new_media_kind.filter(|k| matches!(*k, "sticker" | "animation" | "photo"));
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
                     platform_ref = COALESCE(?4, platform_ref),
                     media_kind = COALESCE(?5, media_kind)
                 WHERE scope = ?1 AND phash = ?2",
                params![sticker_scope, phash, now_ts, new_platform_ref, valid_kind],
            )?;
        } else if new_platform_ref.is_some() || valid_kind.is_some() {
            // For shared `pack/*` rows, only cache bot-global platform asset handle (`platform_ref`
            // / `media_kind`), NEVER mutate `sent_count`, `last_sent_at`, or `feedback_score`!
            tx.execute(
                "UPDATE sticker_bank
                 SET platform_ref = COALESCE(?3, platform_ref),
                     media_kind = COALESCE(?4, media_kind)
                 WHERE scope = ?1 AND phash = ?2",
                params![sticker_scope, phash, new_platform_ref, valid_kind],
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

    /// Returns the **OR** union of recently sent stickers in `chat_scope`:
    /// (sent within `last_n` most recent sends) OR (sent at `last_sent_at >= since_ts`).
    pub fn recent_sent_sticker_phashes_or_since(
        &self,
        chat_scope: &str,
        last_n: usize,
        since_ts: i64,
    ) -> Result<HashSet<String>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = HashSet::new();
        if last_n > 0 {
            let mut stmt = conn.prepare(
                "SELECT phash FROM (
                   SELECT phash, MAX(last_sent_at) AS ts FROM (
                     SELECT phash, last_sent_at FROM sticker_scope_stats
                     WHERE chat_scope = ?1 AND last_sent_at > 0
                     UNION ALL
                     SELECT phash, last_sent_at FROM sticker_bank
                     WHERE scope = ?1 AND last_sent_at > 0
                   )
                   GROUP BY phash
                   ORDER BY ts DESC LIMIT ?2
                 )",
            )?;
            for row in stmt.query_map(params![chat_scope, last_n as i64], |r| {
                r.get::<_, String>(0)
            })? {
                out.insert(row?);
            }
        }
        if since_ts > 0 {
            let mut stmt = conn.prepare(
                "SELECT DISTINCT phash FROM (
                   SELECT phash FROM sticker_scope_stats
                   WHERE chat_scope = ?1 AND last_sent_at >= ?2
                   UNION ALL
                   SELECT phash FROM sticker_bank
                   WHERE scope = ?1 AND last_sent_at >= ?2
                 )",
            )?;
            for row in stmt.query_map(params![chat_scope, since_ts], |r| r.get::<_, String>(0))? {
                out.insert(row?);
            }
        }
        Ok(out)
    }

    /// Counts stickers sent by the bot in `chat_scope` since `since_ts` (for optional `maxSendsPerHour`).
    pub fn count_bot_stickers_since(
        &self,
        chat_scope: &str,
        since_ts: i64,
    ) -> Result<usize, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM events
             WHERE scope = ?1 AND event_type = 'bot_reply' AND ts >= ?2
               AND text_content LIKE '<sticker%'",
            params![chat_scope, since_ts],
            |r| r.get(0),
        )?;
        Ok(count.max(0) as usize)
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
}
