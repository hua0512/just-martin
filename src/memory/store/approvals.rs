//! Hardened SQLite persistence for CaMeL runtime `pending_approvals` (RFC-0005 §4.2).
//!
//! Security & Concurrency Guarantees:
//! - 8-hex CSPRNG `short_id` ($\ge 2^{32}$ space) enforced UNIQUE while `status IN ('PENDING','RESUMING')`.
//! - Atomic CAS claim `PENDING -> RESUMING` (or `REJECTED`) with strict `expires_at > now_ms` guard,
//!   preventing chat + WebUI double-execution races.
//! - Tamper-evident `canonical_binding_sha256` covering `(canonical_tool_id, mcp_schema_sha256, canonical_args)`.
//! - Atomic `tombstone_recall` cancellation scrubbing BOTH `PENDING` and `RESUMING` approvals that
//!   depend on any recalled `source_event_id`.

use super::{MemoryError, ScopedMemoryStore};
use crate::core::types::ActiveScope;
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

/// Default TTL for pending Owner approvals (15 minutes).
pub const DEFAULT_APPROVAL_TTL_MS: i64 = 15 * 60 * 1000;

/// Full persisted row from `pending_approvals`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PendingApprovalRow {
    pub approval_id: String,
    pub short_id: String,
    pub scope: String,
    pub channel_id: String,
    pub run_id: String,
    pub requester_id: String,
    pub tool_name: String,
    pub mcp_schema_sha256: Option<String>,
    pub args_json: String,
    pub canonical_binding_sha256: String,
    pub taint_flags: u16,
    pub source_event_ids: Vec<String>,
    pub checkpoint_json: String,
    pub status: String,
    pub created_at: i64,
    pub expires_at: i64,
    pub resolved_by: Option<String>,
    pub resolved_at: Option<i64>,
}

/// Safe WebUI / DM summary view (omits raw `checkpoint_json` bulk transcript).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PendingApprovalSummary {
    pub approval_id: String,
    pub short_id: String,
    pub scope: String,
    pub channel_id: String,
    pub run_id: String,
    pub requester_id: String,
    pub tool_name: String,
    pub mcp_schema_sha256: Option<String>,
    pub args_json: String,
    pub canonical_binding_sha256: String,
    pub taint_flags: u16,
    pub status: String,
    pub created_at: i64,
    pub expires_at: i64,
    pub resolved_by: Option<String>,
    pub resolved_at: Option<i64>,
}

/// Input for inserting a paused CaMeL approval request.
#[derive(Debug, Clone)]
pub struct NewPendingApproval {
    pub scope: ActiveScope,
    pub channel_id: String,
    pub run_id: String,
    pub requester_id: String,
    pub tool_name: String,
    pub mcp_schema_sha256: Option<String>,
    pub args_json: String,
    pub canonical_binding_sha256: String,
    pub taint_flags: u16,
    pub source_event_ids: Vec<String>,
    pub checkpoint_json: String,
    pub ttl_ms: i64,
}

/// Outcome of an atomic CAS claim on a `pending_approvals` row.
#[derive(Debug, Clone)]
pub enum ApprovalClaimOutcome {
    /// Successfully claimed `PENDING -> RESUMING` for approved execution + resume.
    ClaimedForApprove(Box<PendingApprovalRow>),
    /// Successfully claimed `PENDING -> REJECTED` (returns row so caller may synthesize rejected resume).
    ClaimedForReject(Box<PendingApprovalRow>),
    /// Blocked because one or more `source_event_ids` was recalled (row transitioned to `CANCELLED`).
    CancelledByRecall,
    /// Approval TTL elapsed before resolution (row transitioned to `EXPIRED`).
    Expired,
    /// Already resolved or currently resuming by another caller.
    AlreadyResolved { status: String },
    /// No matching `short_id` exists.
    NotFound,
}

/// Generates an 8-hex-character CSPRNG short approval ID ($\ge 2^{32}$ keyspace).
pub fn generate_short_id_8hex() -> String {
    let mut hasher = Sha256::new();
    hasher.update(Uuid::new_v4().as_bytes());
    hasher.update(Uuid::new_v4().as_bytes());
    let digest = hex::encode(hasher.finalize());
    digest[..8].to_string()
}

fn parse_source_ids_json(raw: &str) -> Vec<String> {
    serde_json::from_str::<Vec<String>>(raw).unwrap_or_default()
}

fn row_from_sqlite(r: &rusqlite::Row<'_>) -> rusqlite::Result<PendingApprovalRow> {
    let src_json: String = r.get(11)?;
    Ok(PendingApprovalRow {
        approval_id: r.get(0)?,
        short_id: r.get(1)?,
        scope: r.get(2)?,
        channel_id: r.get(3)?,
        run_id: r.get(4)?,
        requester_id: r.get(5)?,
        tool_name: r.get(6)?,
        mcp_schema_sha256: r.get(7)?,
        args_json: r.get(8)?,
        canonical_binding_sha256: r.get(9)?,
        taint_flags: r.get::<_, i64>(10)?.clamp(0, u16::MAX as i64) as u16,
        source_event_ids: parse_source_ids_json(&src_json),
        checkpoint_json: r.get(12)?,
        status: r.get(13)?,
        created_at: r.get(14)?,
        expires_at: r.get(15)?,
        resolved_by: r.get(16)?,
        resolved_at: r.get(17)?,
    })
}

fn summary_from_sqlite(r: &rusqlite::Row<'_>) -> rusqlite::Result<PendingApprovalSummary> {
    Ok(PendingApprovalSummary {
        approval_id: r.get(0)?,
        short_id: r.get(1)?,
        scope: r.get(2)?,
        channel_id: r.get(3)?,
        run_id: r.get(4)?,
        requester_id: r.get(5)?,
        tool_name: r.get(6)?,
        mcp_schema_sha256: r.get(7)?,
        args_json: r.get(8)?,
        canonical_binding_sha256: r.get(9)?,
        taint_flags: r.get::<_, i64>(10)?.clamp(0, u16::MAX as i64) as u16,
        status: r.get(11)?,
        created_at: r.get(12)?,
        expires_at: r.get(13)?,
        resolved_by: r.get(14)?,
        resolved_at: r.get(15)?,
    })
}

fn any_source_recalled_in_conn(
    conn: &Connection,
    scope_key: &str,
    source_event_ids: &[String],
) -> Result<bool, rusqlite::Error> {
    for eid in source_event_ids {
        let trimmed = eid.trim();
        if trimmed.is_empty() {
            continue;
        }
        let recalled_ev: i64 = conn.query_row(
            "SELECT EXISTS(
               SELECT 1 FROM events
               WHERE scope = ?1 AND event_id = ?2 AND recalled_at IS NOT NULL
             )",
            params![scope_key, trimmed],
            |r| r.get(0),
        )?;
        if recalled_ev != 0 {
            return Ok(true);
        }
        let pre_tomb: i64 = conn.query_row(
            "SELECT EXISTS(
               SELECT 1 FROM recall_tombstones
               WHERE scope = ?1 AND event_id = ?2
             )",
            params![scope_key, trimmed],
            |r| r.get(0),
        )?;
        if pre_tomb != 0 {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Cancels ALL active (`PENDING` or `RESUMING`) approvals in `scope_key` referencing `recalled_event_id`,
/// wiping `args_json` and `checkpoint_json` inside the same `tombstone_recall` SQLite transaction!
pub(super) fn cancel_approvals_for_recalled_event_in_tx(
    tx: &Transaction<'_>,
    scope_key: &str,
    recalled_event_id: &str,
    requester_filter: Option<&str>,
    now_ts: i64,
) -> Result<usize, rusqlite::Error> {
    let mut stmt = tx.prepare(
        "SELECT approval_id, requester_id, source_event_ids_json
         FROM pending_approvals
         WHERE scope = ?1 AND status IN ('PENDING', 'RESUMING')",
    )?;
    let rows: Vec<(String, String, String)> = stmt
        .query_map(params![scope_key], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    let mut cancelled = 0usize;
    for (approval_id, req_id, src_json) in rows {
        if let Some(req_only) = requester_filter
            && req_id != req_only
        {
            continue;
        }
        let sources = parse_source_ids_json(&src_json);
        if sources.iter().any(|s| s == recalled_event_id) {
            tx.execute(
                "UPDATE pending_approvals
                 SET status = 'CANCELLED',
                     args_json = '{}',
                     checkpoint_json = '{}',
                     resolved_by = 'recall_tombstone',
                     resolved_at = ?1
                 WHERE approval_id = ?2 AND status IN ('PENDING', 'RESUMING')",
                params![now_ts, approval_id],
            )?;
            cancelled += 1;
        }
    }
    Ok(cancelled)
}

pub(in crate::memory) fn list_pending_approvals_conn(
    conn: &Connection,
    scope: Option<&str>,
    status: Option<&str>,
    limit: usize,
) -> Result<Vec<PendingApprovalSummary>, MemoryError> {
    let lim = limit.clamp(1, 200) as i64;
    let mut out = Vec::new();
    match (scope, status) {
        (Some(sc), Some(st)) => {
            let mut stmt = conn.prepare(
                "SELECT approval_id, short_id, scope, channel_id, run_id, requester_id,
                        tool_name, mcp_schema_sha256, args_json, canonical_binding_sha256,
                        taint_flags, status, created_at, expires_at, resolved_by, resolved_at
                 FROM pending_approvals
                 WHERE scope = ?1 AND status = ?2
                 ORDER BY created_at DESC
                 LIMIT ?3",
            )?;
            for row in stmt.query_map(params![sc, st, lim], summary_from_sqlite)? {
                out.push(row?);
            }
        }
        (Some(sc), None) => {
            let mut stmt = conn.prepare(
                "SELECT approval_id, short_id, scope, channel_id, run_id, requester_id,
                        tool_name, mcp_schema_sha256, args_json, canonical_binding_sha256,
                        taint_flags, status, created_at, expires_at, resolved_by, resolved_at
                 FROM pending_approvals
                 WHERE scope = ?1
                 ORDER BY CASE status WHEN 'PENDING' THEN 0 WHEN 'RESUMING' THEN 1 ELSE 2 END,
                          created_at DESC
                 LIMIT ?2",
            )?;
            for row in stmt.query_map(params![sc, lim], summary_from_sqlite)? {
                out.push(row?);
            }
        }
        (None, Some(st)) => {
            let mut stmt = conn.prepare(
                "SELECT approval_id, short_id, scope, channel_id, run_id, requester_id,
                        tool_name, mcp_schema_sha256, args_json, canonical_binding_sha256,
                        taint_flags, status, created_at, expires_at, resolved_by, resolved_at
                 FROM pending_approvals
                 WHERE status = ?1
                 ORDER BY created_at DESC
                 LIMIT ?2",
            )?;
            for row in stmt.query_map(params![st, lim], summary_from_sqlite)? {
                out.push(row?);
            }
        }
        (None, None) => {
            let mut stmt = conn.prepare(
                "SELECT approval_id, short_id, scope, channel_id, run_id, requester_id,
                        tool_name, mcp_schema_sha256, args_json, canonical_binding_sha256,
                        taint_flags, status, created_at, expires_at, resolved_by, resolved_at
                 FROM pending_approvals
                 ORDER BY CASE status WHEN 'PENDING' THEN 0 WHEN 'RESUMING' THEN 1 ELSE 2 END,
                          created_at DESC
                 LIMIT ?1",
            )?;
            for row in stmt.query_map(params![lim], summary_from_sqlite)? {
                out.push(row?);
            }
        }
    }
    Ok(out)
}

impl ScopedMemoryStore {
    /// Persists a paused CaMeL approval request atomically, verifying that no `source_event_ids`
    /// were recalled in flight before inserting. Returns `Ok(None)` if aborted by in-flight recall.
    pub fn insert_pending_approval(
        &self,
        input: &NewPendingApproval,
        now_ts: i64,
    ) -> Result<Option<PendingApprovalRow>, MemoryError> {
        let scope_key = input.scope.to_key();
        let ttl = input.ttl_ms.clamp(30_000, 24 * 60 * 60 * 1000);
        let expires_at = now_ts.saturating_add(ttl);
        let src_json =
            serde_json::to_string(&input.source_event_ids).unwrap_or_else(|_| "[]".to_string());

        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;

        // In-flight recall guard before committing an approval checkpoint!
        if any_source_recalled_in_conn(&tx, &scope_key, &input.source_event_ids)? {
            tx.rollback()?;
            return Ok(None);
        }

        // Expire stale pending rows so expired short_ids never collide.
        tx.execute(
            "UPDATE pending_approvals
             SET status = 'EXPIRED', resolved_at = ?1
             WHERE status = 'PENDING' AND expires_at <= ?1",
            params![now_ts],
        )?;

        let approval_id = format!("apr-{}", Uuid::new_v4());
        let mut short_id = generate_short_id_8hex();
        for _ in 0..8 {
            let exists: i64 = tx.query_row(
                "SELECT EXISTS(
                   SELECT 1 FROM pending_approvals
                   WHERE short_id = ?1 AND status IN ('PENDING', 'RESUMING')
                 )",
                params![short_id],
                |r| r.get(0),
            )?;
            if exists == 0 {
                break;
            }
            short_id = generate_short_id_8hex();
        }

        tx.execute(
            "INSERT INTO pending_approvals (
               approval_id, short_id, scope, channel_id, run_id, requester_id,
               tool_name, mcp_schema_sha256, args_json, canonical_binding_sha256,
               taint_flags, source_event_ids_json, checkpoint_json, status,
               created_at, expires_at
             ) VALUES (
               ?1, ?2, ?3, ?4, ?5, ?6,
               ?7, ?8, ?9, ?10,
               ?11, ?12, ?13, 'PENDING',
               ?14, ?15
             )",
            params![
                approval_id,
                short_id,
                scope_key,
                input.channel_id,
                input.run_id,
                input.requester_id,
                input.tool_name,
                input.mcp_schema_sha256,
                input.args_json,
                input.canonical_binding_sha256,
                input.taint_flags as i64,
                src_json,
                input.checkpoint_json,
                now_ts,
                expires_at,
            ],
        )?;
        tx.commit()?;

        Ok(Some(PendingApprovalRow {
            approval_id,
            short_id,
            scope: scope_key,
            channel_id: input.channel_id.clone(),
            run_id: input.run_id.clone(),
            requester_id: input.requester_id.clone(),
            tool_name: input.tool_name.clone(),
            mcp_schema_sha256: input.mcp_schema_sha256.clone(),
            args_json: input.args_json.clone(),
            canonical_binding_sha256: input.canonical_binding_sha256.clone(),
            taint_flags: input.taint_flags,
            source_event_ids: input.source_event_ids.clone(),
            checkpoint_json: input.checkpoint_json.clone(),
            status: "PENDING".to_string(),
            created_at: now_ts,
            expires_at,
            resolved_by: None,
            resolved_at: None,
        }))
    }

    /// Atomically claims a pending approval by 8-hex `short_id` using SQLite CAS:
    /// `UPDATE pending_approvals SET status = 'RESUMING' WHERE short_id = ?1 AND status = 'PENDING' AND expires_at > ?2`.
    ///
    /// Guarantees zero double-execution races between `/approve` in DM and WebUI admin API,
    /// rejects expired rows, and aborts with `CancelledByRecall` if any source event was recalled.
    pub fn claim_pending_approval_cas(
        &self,
        short_id_raw: &str,
        resolver_id: &str,
        approve: bool,
        now_ts: i64,
    ) -> Result<ApprovalClaimOutcome, MemoryError> {
        let short_id = short_id_raw.trim().to_ascii_lowercase();
        if short_id.len() != 8 || !short_id.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(ApprovalClaimOutcome::NotFound);
        }

        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;

        // Mark any expired PENDING rows first so CAS diagnostics are exact.
        tx.execute(
            "UPDATE pending_approvals
             SET status = 'EXPIRED', resolved_at = ?1
             WHERE short_id = ?2 AND status = 'PENDING' AND expires_at <= ?1",
            params![now_ts, short_id],
        )?;

        let target_status = if approve { "RESUMING" } else { "REJECTED" };
        let updated = tx.execute(
            "UPDATE pending_approvals
             SET status = ?1, resolved_by = ?2, resolved_at = ?3
             WHERE short_id = ?4 AND status = 'PENDING' AND expires_at > ?3",
            params![target_status, resolver_id, now_ts, short_id],
        )?;

        if updated == 0 {
            let existing_status: Option<String> = tx
                .query_row(
                    "SELECT status FROM pending_approvals
                     WHERE short_id = ?1
                     ORDER BY created_at DESC
                     LIMIT 1",
                    params![short_id],
                    |r| r.get(0),
                )
                .optional()?;
            tx.commit()?;
            return Ok(match existing_status.as_deref() {
                None => ApprovalClaimOutcome::NotFound,
                Some("EXPIRED") => ApprovalClaimOutcome::Expired,
                Some("CANCELLED") => ApprovalClaimOutcome::CancelledByRecall,
                Some(other) => ApprovalClaimOutcome::AlreadyResolved {
                    status: other.to_string(),
                },
            });
        }

        let row = tx.query_row(
            "SELECT approval_id, short_id, scope, channel_id, run_id, requester_id,
                    tool_name, mcp_schema_sha256, args_json, canonical_binding_sha256,
                    taint_flags, source_event_ids_json, checkpoint_json, status,
                    created_at, expires_at, resolved_by, resolved_at
             FROM pending_approvals
             WHERE short_id = ?1 AND status = ?2
             ORDER BY created_at DESC
             LIMIT 1",
            params![short_id, target_status],
            row_from_sqlite,
        )?;

        if any_source_recalled_in_conn(&tx, &row.scope, &row.source_event_ids)? {
            tx.execute(
                "UPDATE pending_approvals
                 SET status = 'CANCELLED',
                     args_json = '{}',
                     checkpoint_json = '{}',
                     resolved_by = 'recall_tombstone',
                     resolved_at = ?1
                 WHERE approval_id = ?2",
                params![now_ts, row.approval_id],
            )?;
            tx.commit()?;
            return Ok(ApprovalClaimOutcome::CancelledByRecall);
        }

        tx.commit()?;
        Ok(if approve {
            ApprovalClaimOutcome::ClaimedForApprove(Box::new(row))
        } else {
            ApprovalClaimOutcome::ClaimedForReject(Box::new(row))
        })
    }

    /// Reads a pending approval by `approval_id` (used during `ApprovalResume` re-verification).
    pub fn get_pending_approval_by_id(
        &self,
        approval_id: &str,
    ) -> Result<Option<PendingApprovalRow>, MemoryError> {
        let conn = self.lock_conn();
        let row = conn
            .query_row(
                "SELECT approval_id, short_id, scope, channel_id, run_id, requester_id,
                        tool_name, mcp_schema_sha256, args_json, canonical_binding_sha256,
                        taint_flags, source_event_ids_json, checkpoint_json, status,
                        created_at, expires_at, resolved_by, resolved_at
                 FROM pending_approvals
                 WHERE approval_id = ?1",
                params![approval_id],
                row_from_sqlite,
            )
            .optional()?;
        Ok(row)
    }

    /// Re-verifies that `approval_id` is still in `RESUMING` state and NONE of its `source_event_ids`
    /// were recalled since claim. Returns `false` if a racing `tombstone_recall` cancelled it!
    pub fn verify_approval_still_resuming(&self, approval_id: &str) -> Result<bool, MemoryError> {
        let conn = self.lock_conn();
        let row = conn
            .query_row(
                "SELECT scope, status, source_event_ids_json
                 FROM pending_approvals
                 WHERE approval_id = ?1",
                params![approval_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()?;
        let Some((scope_key, status, src_json)) = row else {
            return Ok(false);
        };
        if status != "RESUMING" {
            return Ok(false);
        }
        let sources = parse_source_ids_json(&src_json);
        Ok(!any_source_recalled_in_conn(&conn, &scope_key, &sources)?)
    }

    /// Atomically transitions a `RESUMING` approval to its terminal status (`APPROVED` | `CANCELLED` | `REJECTED`).
    /// Returns `true` iff the row was still `RESUMING` (false if `tombstone_recall` already cancelled it).
    pub fn finalize_resumed_approval(
        &self,
        approval_id: &str,
        final_status: &str,
        now_ts: i64,
    ) -> Result<bool, MemoryError> {
        if !matches!(final_status, "APPROVED" | "CANCELLED" | "REJECTED") {
            return Err(MemoryError::PolicyViolation(format!(
                "invalid terminal approval status `{final_status}`"
            )));
        }
        let conn = self.lock_conn();
        let updated = conn.execute(
            "UPDATE pending_approvals
             SET status = ?1, resolved_at = ?2, checkpoint_json = '{}'
             WHERE approval_id = ?3 AND status = 'RESUMING'",
            params![final_status, now_ts, approval_id],
        )?;
        Ok(updated > 0)
    }

    /// Lists approval summaries (for WebUI & diagnostics).
    pub fn list_pending_approvals(
        &self,
        scope: Option<&str>,
        status: Option<&str>,
        limit: usize,
    ) -> Result<Vec<PendingApprovalSummary>, MemoryError> {
        let conn = self.lock_conn();
        list_pending_approvals_conn(&conn, scope, status, limit)
    }
}
