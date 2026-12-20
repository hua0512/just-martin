//! MCP cryptographic tool pin storage, FTS5 catalog indexing, and tool embeddings.

use crate::memory::store::{MemoryError, ScopedMemoryStore};
use crate::memory::v2_store::build_fts_or_query;
use rusqlite::params;
use std::collections::HashMap;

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
        let fts_seg = if pin.status == McpPinStatus::Approved {
            let param_names: Vec<String> =
                serde_json::from_str::<serde_json::Value>(&pin.input_schema_json)
                    .ok()
                    .and_then(|v| {
                        v.get("properties")
                            .and_then(|p| p.as_object())
                            .map(|m| m.keys().cloned().collect())
                    })
                    .unwrap_or_default();
            let raw = format!(
                "{} {} {} {}",
                pin.server_id,
                pin.tool_name,
                pin.description,
                param_names.join(" ")
            );
            Some(self.segment_for_search(&raw))
        } else {
            None
        };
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
        tx.execute(
            "DELETE FROM mcp_tools_fts WHERE canonical_id = ?1",
            params![pin.canonical_id],
        )?;
        if let Some(ref seg) = fts_seg
            && !seg.trim().is_empty()
        {
            tx.execute(
                "INSERT INTO mcp_tools_fts (canonical_id, server_id, text_segmented)
                 VALUES (?1, ?2, ?3)",
                params![pin.canonical_id, pin.server_id, seg],
            )?;
        }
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
                tx.execute(
                    "DELETE FROM mcp_tools_fts
                     WHERE canonical_id IN (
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
                tx.execute(
                    "DELETE FROM mcp_tools_fts WHERE server_id = ?1",
                    params![server_id],
                )?;
                n
            }
        };
        if status == McpPinStatus::Approved && changed > 0 {
            let mut sel = tx.prepare(
                "SELECT canonical_id, server_id, tool_name, description, input_schema_json
                 FROM mcp_tool_pins
                 WHERE server_id = ?1 AND status = 'APPROVED'",
            )?;
            let rows: Vec<(String, String, String, String, String)> = sel
                .query_map(params![server_id], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            drop(sel);
            tx.execute(
                "DELETE FROM mcp_tools_fts WHERE server_id = ?1",
                params![server_id],
            )?;
            for (cid, sid, tname, desc, schema_json) in rows {
                let param_names: Vec<String> =
                    serde_json::from_str::<serde_json::Value>(&schema_json)
                        .ok()
                        .and_then(|v| {
                            v.get("properties")
                                .and_then(|p| p.as_object())
                                .map(|m| m.keys().cloned().collect())
                        })
                        .unwrap_or_default();
                let seg = self
                    .segment_for_search(&format!("{sid} {tname} {desc} {}", param_names.join(" ")));
                if !seg.trim().is_empty() {
                    tx.execute(
                        "INSERT INTO mcp_tools_fts (canonical_id, server_id, text_segmented)
                         VALUES (?1, ?2, ?3)",
                        params![cid, sid, seg],
                    )?;
                }
            }
        }
        tx.commit()?;
        Ok(changed)
    }

    /// Backfills `mcp_tools_fts` from existing `APPROVED` rows in `mcp_tool_pins` when upgrading an
    /// existing V2 database whose `mcp_tools_fts` table is empty.
    pub fn backfill_mcp_tools_fts_if_empty(&self) -> Result<usize, MemoryError> {
        let rows: Vec<(String, String, String, String, String)> = {
            let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            let fts_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM mcp_tools_fts", [], |r| r.get(0))
                .unwrap_or(0);
            if fts_count > 0 {
                return Ok(0);
            }
            let mut stmt = conn.prepare(
                "SELECT canonical_id, server_id, tool_name, description, input_schema_json
                 FROM mcp_tool_pins WHERE status = 'APPROVED'",
            )?;
            stmt.query_map([], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })?
            .collect::<Result<Vec<_>, _>>()?
        };
        if rows.is_empty() {
            return Ok(0);
        }
        let segmented: Vec<(String, String, String)> = rows
            .into_iter()
            .filter_map(|(cid, sid, tname, desc, schema_json)| {
                let param_names: Vec<String> =
                    serde_json::from_str::<serde_json::Value>(&schema_json)
                        .ok()
                        .and_then(|v| {
                            v.get("properties")
                                .and_then(|p| p.as_object())
                                .map(|m| m.keys().cloned().collect())
                        })
                        .unwrap_or_default();
                let seg = self
                    .segment_for_search(&format!("{sid} {tname} {desc} {}", param_names.join(" ")));
                (!seg.trim().is_empty()).then_some((cid, sid, seg))
            })
            .collect();
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let mut inserted = 0usize;
        for (cid, sid, seg) in &segmented {
            tx.execute(
                "INSERT INTO mcp_tools_fts (canonical_id, server_id, text_segmented)
                 VALUES (?1, ?2, ?3)",
                params![cid, sid, seg],
            )?;
            inserted += 1;
        }
        tx.commit()?;
        Ok(inserted)
    }

    /// Replaces `mcp_tools_fts` entries for a server using enriched catalog text (including configured aliases).
    pub fn sync_mcp_server_fts(
        &self,
        server_id: &str,
        approved_entries: &[(String, String)],
    ) -> Result<(), MemoryError> {
        let segmented: Vec<(String, String)> = approved_entries
            .iter()
            .map(|(cid, raw)| (cid.clone(), self.segment_for_search(raw)))
            .filter(|(_, seg)| !seg.trim().is_empty())
            .collect();
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM mcp_tools_fts WHERE server_id = ?1",
            params![server_id],
        )?;
        for (cid, seg) in &segmented {
            tx.execute(
                "INSERT INTO mcp_tools_fts (canonical_id, server_id, text_segmented)
                 VALUES (?1, ?2, ?3)",
                params![cid, server_id, seg],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// SQLite FTS5 BM25 search over `mcp_tools_fts`, strictly pre-filtered inside SQL to
    /// `allowed_canonical_ids` BEFORE `LIMIT` (Authorization-Before-Discovery invariant: unauthorized
    /// servers' tools can never leak or starve authorized tools out of top-K).
    pub fn search_mcp_tools_fts(
        &self,
        allowed_canonical_ids: &[String],
        query_terms: &[String],
        limit: usize,
    ) -> Result<Vec<(String, f64)>, MemoryError> {
        if allowed_canonical_ids.is_empty() || query_terms.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let Some(fts_query) = build_fts_or_query(query_terms) else {
            return Ok(Vec::new());
        };
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut merged: Vec<(String, f64)> = Vec::new();
        for chunk in allowed_canonical_ids.chunks(400) {
            let placeholders = (0..chunk.len())
                .map(|i| format!("?{}", i + 2))
                .collect::<Vec<_>>()
                .join(", ");
            let limit_param_idx = chunk.len() + 2;
            let sql = format!(
                "SELECT canonical_id, bm25(mcp_tools_fts) AS rank
                 FROM mcp_tools_fts
                 WHERE mcp_tools_fts MATCH ?1
                   AND canonical_id IN ({placeholders})
                 ORDER BY rank ASC
                 LIMIT ?{limit_param_idx}"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut bound: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(chunk.len() + 2);
            bound.push(&fts_query);
            for cid in chunk {
                bound.push(cid);
            }
            let lim_i64 = limit as i64;
            bound.push(&lim_i64);
            let rows = stmt.query_map(rusqlite::params_from_iter(bound), |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
            })?;
            for row in rows {
                let (cid, rank) = row?;
                merged.push((cid, -rank));
            }
        }
        merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        merged.truncate(limit);
        Ok(merged)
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
}
