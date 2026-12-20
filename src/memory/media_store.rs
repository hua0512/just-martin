//! Scoped L0/L1/L2 image & vision understanding cache and atomic recall sighting scrubbing.

use crate::memory::store::{MemoryError, ScopedMemoryStore};
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::HashSet;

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

/// Recent cached visual summary bound to a specific non-recalled event in `scope`,
/// injected read-only into Zone 4 so cross-turn follow-ups see what an earlier image
/// depicted without mutating historical Zone 3 `events.payload_json` (preserving KV-Cache).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecentMediaCaption {
    pub seq: i64,
    pub event_id: String,
    pub actor_name: String,
    pub ts: i64,
    pub summary_text: String,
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
    // =========================================================================
    // Scoped Image & Vision Understanding Cache (L0/L1/L2)
    // =========================================================================

    pub fn lookup_media_cache_by_unique_id(
        &self,
        scope_key: &str,
        platform_unique_id: &str,
        now_ts: i64,
    ) -> Result<Option<MediaCacheEntry>, MemoryError> {
        self.lookup_media_cache_by_unique_id_ttl(
            scope_key,
            platform_unique_id,
            7 * 86_400 * 1_000,
            now_ts,
        )
    }

    pub fn lookup_media_cache_by_unique_id_ttl(
        &self,
        scope_key: &str,
        platform_unique_id: &str,
        ttl_ms: i64,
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
            if ttl_ms > 0 && now_ts.saturating_sub(e.last_hit_at) > ttl_ms {
                return Ok(None);
            }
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
        self.lookup_media_cache_by_sha256_ttl(scope_key, sha256, 7 * 86_400 * 1_000, now_ts)
    }

    pub fn lookup_media_cache_by_sha256_ttl(
        &self,
        scope_key: &str,
        sha256: &str,
        ttl_ms: i64,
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
        if let Some(ref e) = entry {
            if ttl_ms > 0 && now_ts.saturating_sub(e.last_hit_at) > ttl_ms {
                return Ok(None);
            }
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
        self.list_media_cache_phashes_in_scope_since(scope_key, 0, limit)
    }

    pub fn list_media_cache_phashes_in_scope_since(
        &self,
        scope_key: &str,
        min_last_hit_at: i64,
        limit: usize,
    ) -> Result<Vec<MediaCacheEntry>, MemoryError> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT scope, sha256, platform_unique_id, phash, mime_type, summary_text,
                    is_complex_detail, cached_thumb_path, created_at, last_hit_at
             FROM media_understanding_cache
             WHERE scope = ?1 AND phash IS NOT NULL AND phash != '' AND last_hit_at >= ?2
             ORDER BY last_hit_at DESC LIMIT ?3",
        )?;
        let rows = stmt
            .query_map(
                params![scope_key, min_last_hit_at, limit as i64],
                row_to_media_cache,
            )?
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

    /// Lists recent hash-cached visual captions for non-recalled messages in `scope_key`
    /// within the latest `recent_event_window` visible events (respecting `as_of_seq`).
    /// Skips captions already baked verbatim into `events.payload_json` (Stage 0.0 L0 hits)
    /// and returns up to `max_items` in chronological order (oldest -> newest).
    pub fn list_recent_media_captions_for_scope(
        &self,
        scope_key: &str,
        as_of_seq: Option<i64>,
        recent_event_window: usize,
        max_items: usize,
    ) -> Result<Vec<RecentMediaCaption>, MemoryError> {
        if recent_event_window == 0 || max_items == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let max_seq = as_of_seq.unwrap_or(i64::MAX);
        let fetch_limit = (max_items * 3).max(8) as i64;
        let mut stmt = conn.prepare(
            "SELECT e.seq, e.event_id, COALESCE(e.actor_name, e.actor_id), e.ts, c.summary_text, e.payload_json
             FROM (
               SELECT seq, scope, event_id, actor_id, actor_name, ts, payload_json
               FROM events
               WHERE scope = ?1 AND seq <= ?2 AND recalled_at IS NULL
                 AND event_type IN ('message', 'bot_reply', 'bot_followup', 'external_self_msg')
               ORDER BY seq DESC
               LIMIT ?3
             ) e
             JOIN media_cache_sightings s
               ON s.scope = e.scope AND s.event_id = e.event_id
             JOIN media_understanding_cache c
               ON c.scope = s.scope AND c.sha256 = s.sha256
             ORDER BY e.seq DESC
             LIMIT ?4",
        )?;
        let mut out: Vec<RecentMediaCaption> = Vec::with_capacity(max_items);
        let mut seen: HashSet<(String, String)> = HashSet::new();
        for row in stmt.query_map(
            params![scope_key, max_seq, recent_event_window as i64, fetch_limit],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                ))
            },
        )? {
            let (seq, event_id, actor_name, ts, summary_text, payload_json) = row?;
            let clean = summary_text.trim();
            if clean.is_empty() || payload_json.contains(clean) {
                continue;
            }
            if !seen.insert((event_id.clone(), clean.to_string())) {
                continue;
            }
            out.push(RecentMediaCaption {
                seq,
                event_id,
                actor_name,
                ts,
                summary_text: clean.to_string(),
            });
            if out.len() >= max_items {
                break;
            }
        }
        out.reverse();
        Ok(out)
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
