//! Durable SQLite backing store for the Unified `WakeupBus` (`wakeup_jobs`, RFC-0005 §4.3).
//!
//! Consolidates `ReminderText`, `AgentWorkflow`, `InboundWebhook`, `ApprovalResume`,
//! `ProactiveCheckin`, `ProactiveFollowup`, and `OfflineMaintenance` into a single transactional queue with:
//! - Atomic `SCHEDULED -> RUNNING` claiming so concurrent workers never double-fire a job;
//! - Normalized output SHA-256 deduplication (`deliver_if_changed`) for quiet monitoring workflows;
//! - Per-scope active workflow caps (`workflowMaxPerScope`) and rolling 24h daily run caps
//!   (`workflowDailyRunsCap`);
//! - Atomic `tombstone_recall` cancellation for any job bound to a recalled `source_event_id`.

use super::{MemoryError, ScopedMemoryStore};
use crate::core::types::{ActiveScope, TrustTier};
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

/// Unified WakeupBus job kind (RFC-0005 §4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WakeupJobKind {
    ReminderText,
    AgentWorkflow,
    InboundWebhook,
    ApprovalResume,
    ProactiveCheckin,
    /// Asks one person how a plan they mentioned went.
    ProactiveFollowup,
    OfflineMaintenance,
}

impl WakeupJobKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReminderText => "ReminderText",
            Self::AgentWorkflow => "AgentWorkflow",
            Self::InboundWebhook => "InboundWebhook",
            Self::ApprovalResume => "ApprovalResume",
            Self::ProactiveCheckin => "ProactiveCheckin",
            Self::ProactiveFollowup => "ProactiveFollowup",
            Self::OfflineMaintenance => "OfflineMaintenance",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "ReminderText" => Some(Self::ReminderText),
            "AgentWorkflow" => Some(Self::AgentWorkflow),
            "InboundWebhook" => Some(Self::InboundWebhook),
            "ApprovalResume" => Some(Self::ApprovalResume),
            "ProactiveCheckin" => Some(Self::ProactiveCheckin),
            "ProactiveFollowup" => Some(Self::ProactiveFollowup),
            "OfflineMaintenance" => Some(Self::OfflineMaintenance),
            _ => None,
        }
    }
}

/// One persisted row from `wakeup_jobs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WakeupJobRow {
    pub job_id: String,
    pub short_id: String,
    pub kind: WakeupJobKind,
    pub scope: String,
    pub channel_id: String,
    pub requester_id: String,
    pub effective_tier: String,
    pub schedule_kind: String,
    pub cron_expr: Option<String>,
    pub tz_spec: String,
    pub run_at: i64,
    pub status: String,
    pub payload_json: String,
    pub source_event_ids: Vec<String>,
    pub deliver_if_changed: bool,
    pub last_output_sha256: Option<String>,
    pub fire_count: u32,
    pub max_fires: u32,
    pub consecutive_failures: u32,
    pub last_fired_at: Option<i64>,
    pub created_at: i64,
    pub updated_at: i64,
}

/// Input for enqueuing a durable `wakeup_jobs` entry.
#[derive(Debug, Clone)]
pub struct NewWakeupJob {
    pub kind: WakeupJobKind,
    pub scope: String,
    pub channel_id: String,
    pub requester_id: String,
    pub effective_tier: TrustTier,
    pub schedule_kind: String,
    pub cron_expr: Option<String>,
    pub tz_spec: String,
    pub run_at: i64,
    pub payload_json: String,
    pub source_event_ids: Vec<String>,
    pub deliver_if_changed: bool,
    pub max_fires: u32,
}

/// Computes normalized SHA-256 over workflow output text for `deliver_if_changed` deduplication
/// (ignores trailing whitespace, collapses runs of whitespace, and normalizes line endings).
pub fn normalized_output_sha256(text: &str) -> String {
    let normalized = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let mut hasher = Sha256::new();
    hasher.update(normalized.as_bytes());
    hex::encode(hasher.finalize())
}

fn generate_job_short_id() -> String {
    let mut hasher = Sha256::new();
    hasher.update(Uuid::new_v4().as_bytes());
    hex::encode(hasher.finalize())[..8].to_string()
}

fn row_from_sqlite(r: &rusqlite::Row<'_>) -> rusqlite::Result<WakeupJobRow> {
    let kind_str: String = r.get(2)?;
    let kind = WakeupJobKind::parse(&kind_str).unwrap_or(WakeupJobKind::ReminderText);
    let src_json: String = r.get(13)?;
    let source_event_ids: Vec<String> = serde_json::from_str(&src_json).unwrap_or_default();
    Ok(WakeupJobRow {
        job_id: r.get(0)?,
        short_id: r.get(1)?,
        kind,
        scope: r.get(3)?,
        channel_id: r.get(4)?,
        requester_id: r.get(5)?,
        effective_tier: r.get(6)?,
        schedule_kind: r.get(7)?,
        cron_expr: r.get(8)?,
        tz_spec: r.get(9)?,
        run_at: r.get(10)?,
        status: r.get(11)?,
        payload_json: r.get(12)?,
        source_event_ids,
        deliver_if_changed: r.get::<_, i64>(14)? != 0,
        last_output_sha256: r.get(15)?,
        fire_count: r.get::<_, i64>(16)?.max(0) as u32,
        max_fires: r.get::<_, i64>(17)?.max(1) as u32,
        consecutive_failures: r.get::<_, i64>(18)?.max(0) as u32,
        last_fired_at: r.get(19)?,
        created_at: r.get(20)?,
        updated_at: r.get(21)?,
    })
}

/// Cancels scheduled or running `wakeup_jobs` bound to a recalled `source_event_id` inside
/// `tombstone_recall`'s SQLite transaction.
pub(super) fn cancel_wakeup_jobs_for_recalled_event_in_tx(
    tx: &Transaction<'_>,
    scope_key: &str,
    recalled_event_id: &str,
    requester_filter: Option<&str>,
    now_ts: i64,
) -> Result<usize, rusqlite::Error> {
    let mut stmt = tx.prepare(
        "SELECT job_id, requester_id, source_event_ids_json
         FROM wakeup_jobs
         WHERE scope = ?1 AND status IN ('SCHEDULED', 'RUNNING')",
    )?;
    let rows: Vec<(String, String, String)> = stmt
        .query_map(params![scope_key], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    let mut cancelled = 0usize;
    for (job_id, req_id, src_json) in rows {
        if let Some(req_only) = requester_filter
            && req_id != req_only
        {
            continue;
        }
        let sources: Vec<String> = serde_json::from_str(&src_json).unwrap_or_default();
        if sources.iter().any(|s| s == recalled_event_id) {
            tx.execute(
                "UPDATE wakeup_jobs
                 SET status = 'CANCELLED', payload_json = '{}', updated_at = ?1
                 WHERE job_id = ?2 AND status IN ('SCHEDULED', 'RUNNING')",
                params![now_ts, job_id],
            )?;
            cancelled += 1;
        }
    }
    Ok(cancelled)
}

pub(in crate::memory) fn list_wakeup_jobs_conn(
    conn: &Connection,
    scope: Option<&str>,
    kind: Option<WakeupJobKind>,
    status: Option<&str>,
    limit: usize,
) -> Result<Vec<WakeupJobRow>, MemoryError> {
    let lim = limit.clamp(1, 200) as i64;
    let mut sql = String::from(
        "SELECT job_id, short_id, kind, scope, channel_id, requester_id, effective_tier,
                schedule_kind, cron_expr, tz_spec, run_at, status, payload_json,
                source_event_ids_json, deliver_if_changed, last_output_sha256,
                fire_count, max_fires, consecutive_failures, last_fired_at,
                created_at, updated_at
         FROM wakeup_jobs
         WHERE 1 = 1",
    );
    let mut bind_vals: Vec<rusqlite::types::Value> = Vec::new();
    if let Some(sc) = scope {
        bind_vals.push(sc.to_string().into());
        sql.push_str(&format!(" AND scope = ?{}", bind_vals.len()));
    }
    if let Some(k) = kind {
        bind_vals.push(k.as_str().to_string().into());
        sql.push_str(&format!(" AND kind = ?{}", bind_vals.len()));
    }
    if let Some(st) = status {
        bind_vals.push(st.to_string().into());
        sql.push_str(&format!(" AND status = ?{}", bind_vals.len()));
    }
    bind_vals.push(lim.into());
    sql.push_str(&format!(
        " ORDER BY CASE status WHEN 'SCHEDULED' THEN 0 WHEN 'RUNNING' THEN 1 ELSE 2 END, run_at ASC LIMIT ?{}",
        bind_vals.len()
    ));

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt
        .query_map(rusqlite::params_from_iter(bind_vals), row_from_sqlite)?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

impl ScopedMemoryStore {
    /// Enqueues a durable wakeup job into `wakeup_jobs`.
    pub fn insert_wakeup_job(
        &self,
        input: &NewWakeupJob,
        now_ts: i64,
    ) -> Result<WakeupJobRow, MemoryError> {
        let job_id = format!("wk-{}", Uuid::new_v4());
        let short_id = generate_job_short_id();
        let src_json =
            serde_json::to_string(&input.source_event_ids).unwrap_or_else(|_| "[]".to_string());
        let max_fires = input.max_fires.max(1);
        let sched = if input.schedule_kind == "cron" {
            "cron"
        } else {
            "once"
        };

        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        if !input.source_event_ids.is_empty() {
            for eid in &input.source_event_ids {
                let trimmed = eid.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let recalled_ev: i64 = tx.query_row(
                    "SELECT EXISTS(
                       SELECT 1 FROM events
                       WHERE scope = ?1 AND event_id = ?2 AND recalled_at IS NOT NULL
                     )",
                    params![input.scope, trimmed],
                    |r| r.get(0),
                )?;
                let pre_tomb: i64 = tx.query_row(
                    "SELECT EXISTS(
                       SELECT 1 FROM recall_tombstones
                       WHERE scope = ?1 AND event_id = ?2
                     )",
                    params![input.scope, trimmed],
                    |r| r.get(0),
                )?;
                if recalled_ev != 0 || pre_tomb != 0 {
                    tx.rollback()?;
                    return Err(MemoryError::PolicyViolation(format!(
                        "cannot schedule wakeup job: source event `{trimmed}` was already recalled"
                    )));
                }
            }
        }
        tx.execute(
            "INSERT INTO wakeup_jobs (
               job_id, short_id, kind, scope, channel_id, requester_id, effective_tier,
               schedule_kind, cron_expr, tz_spec, run_at, status, payload_json,
               source_event_ids_json, deliver_if_changed, fire_count, max_fires,
               consecutive_failures, created_at, updated_at
             ) VALUES (
               ?1, ?2, ?3, ?4, ?5, ?6, ?7,
               ?8, ?9, ?10, ?11, 'SCHEDULED', ?12,
               ?13, ?14, 0, ?15,
               0, ?16, ?16
             )",
            params![
                job_id,
                short_id,
                input.kind.as_str(),
                input.scope,
                input.channel_id,
                input.requester_id,
                input.effective_tier.as_str(),
                sched,
                input.cron_expr,
                input.tz_spec,
                input.run_at,
                input.payload_json,
                src_json,
                if input.deliver_if_changed { 1 } else { 0 },
                max_fires as i64,
                now_ts,
            ],
        )?;
        tx.commit()?;

        Ok(WakeupJobRow {
            job_id,
            short_id,
            kind: input.kind,
            scope: input.scope.clone(),
            channel_id: input.channel_id.clone(),
            requester_id: input.requester_id.clone(),
            effective_tier: input.effective_tier.as_str().to_string(),
            schedule_kind: sched.to_string(),
            cron_expr: input.cron_expr.clone(),
            tz_spec: input.tz_spec.clone(),
            run_at: input.run_at,
            status: "SCHEDULED".to_string(),
            payload_json: input.payload_json.clone(),
            source_event_ids: input.source_event_ids.clone(),
            deliver_if_changed: input.deliver_if_changed,
            last_output_sha256: None,
            fire_count: 0,
            max_fires,
            consecutive_failures: 0,
            last_fired_at: None,
            created_at: now_ts,
            updated_at: now_ts,
        })
    }

    /// Atomically claims up to `limit` due `SCHEDULED` jobs (`run_at <= now_ts`) into `RUNNING`
    /// inside a single SQLite transaction.
    pub fn claim_due_wakeup_jobs(
        &self,
        now_ts: i64,
        limit: usize,
    ) -> Result<Vec<WakeupJobRow>, MemoryError> {
        let lim = limit.clamp(1, 32) as i64;
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;

        let mut stmt = tx.prepare(
            "SELECT job_id, short_id, kind, scope, channel_id, requester_id, effective_tier,
                    schedule_kind, cron_expr, tz_spec, run_at, status, payload_json,
                    source_event_ids_json, deliver_if_changed, last_output_sha256,
                    fire_count, max_fires, consecutive_failures, last_fired_at,
                    created_at, updated_at
             FROM wakeup_jobs
             WHERE status = 'SCHEDULED' AND run_at <= ?1
             ORDER BY CASE kind WHEN 'ApprovalResume' THEN 0 WHEN 'InboundWebhook' THEN 1 ELSE 2 END,
                      run_at ASC
             LIMIT ?2",
        )?;
        let mut due = stmt
            .query_map(params![now_ts, lim], row_from_sqlite)?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);

        for job in &mut due {
            tx.execute(
                "UPDATE wakeup_jobs SET status = 'RUNNING', updated_at = ?1
                 WHERE job_id = ?2 AND status = 'SCHEDULED'",
                params![now_ts, job.job_id],
            )?;
            job.status = "RUNNING".to_string();
            job.updated_at = now_ts;
        }
        tx.commit()?;
        Ok(due)
    }

    /// Completes a claimed `RUNNING` job: for recurring cron jobs with remaining budget (`fire_count < max_fires`),
    /// schedules `next_run_at`; otherwise marks `COMPLETED`. Also stores `new_output_sha256` for `deliver_if_changed`.
    pub fn complete_wakeup_job(
        &self,
        job_id: &str,
        new_output_sha256: Option<&str>,
        next_run_at: Option<i64>,
        now_ts: i64,
    ) -> Result<bool, MemoryError> {
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        let row: Option<(i64, i64, String, String, String)> = tx
            .query_row(
                "SELECT fire_count, max_fires, schedule_kind, scope, kind
                 FROM wakeup_jobs
                 WHERE job_id = ?1 AND status = 'RUNNING'",
                params![job_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;
        let Some((prev_fires, max_fires, sched_kind, scope_key, kind_str)) = row else {
            tx.rollback()?;
            return Ok(false);
        };
        tx.execute(
            "INSERT INTO wakeup_job_runs (job_id, scope, kind, fired_at) VALUES (?1, ?2, ?3, ?4)",
            params![job_id, scope_key, kind_str, now_ts],
        )?;
        let next_fires = prev_fires.saturating_add(1);
        let reschedule = sched_kind == "cron" && next_fires < max_fires && next_run_at.is_some();
        if reschedule {
            tx.execute(
                "UPDATE wakeup_jobs
                 SET status = 'SCHEDULED',
                     run_at = ?1,
                     fire_count = ?2,
                     consecutive_failures = 0,
                     last_fired_at = ?3,
                     last_output_sha256 = COALESCE(?4, last_output_sha256),
                     updated_at = ?3
                 WHERE job_id = ?5 AND status = 'RUNNING'",
                params![
                    next_run_at.unwrap(),
                    next_fires,
                    now_ts,
                    new_output_sha256,
                    job_id
                ],
            )?;
        } else {
            tx.execute(
                "UPDATE wakeup_jobs
                 SET status = 'COMPLETED',
                     fire_count = ?1,
                     consecutive_failures = 0,
                     last_fired_at = ?2,
                     last_output_sha256 = COALESCE(?3, last_output_sha256),
                     updated_at = ?2
                 WHERE job_id = ?4 AND status = 'RUNNING'",
                params![next_fires, now_ts, new_output_sha256, job_id],
            )?;
        }
        tx.commit()?;
        Ok(true)
    }

    /// Records a failure on a claimed `RUNNING` job; reschedules cron jobs with backoff up to 3 consecutive failures.
    pub fn fail_wakeup_job(
        &self,
        job_id: &str,
        next_run_at: Option<i64>,
        now_ts: i64,
    ) -> Result<(), MemoryError> {
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        let row: Option<(i64, String, String, String)> = tx
            .query_row(
                "SELECT consecutive_failures, schedule_kind, scope, kind
                 FROM wakeup_jobs
                 WHERE job_id = ?1 AND status = 'RUNNING'",
                params![job_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        if let Some((prev_fails, sched_kind, scope_key, kind_str)) = row {
            tx.execute(
                "INSERT INTO wakeup_job_runs (job_id, scope, kind, fired_at) VALUES (?1, ?2, ?3, ?4)",
                params![job_id, scope_key, kind_str, now_ts],
            )?;
            let fails = prev_fails.saturating_add(1);
            if sched_kind == "cron"
                && fails < 3
                && let Some(next_at) = next_run_at
            {
                tx.execute(
                    "UPDATE wakeup_jobs
                     SET status = 'SCHEDULED', run_at = ?1, consecutive_failures = ?2, updated_at = ?3
                     WHERE job_id = ?4",
                    params![next_at, fails, now_ts, job_id],
                )?;
            } else {
                tx.execute(
                    "UPDATE wakeup_jobs
                     SET status = 'FAILED', consecutive_failures = ?1, updated_at = ?2
                     WHERE job_id = ?3",
                    params![fails, now_ts, job_id],
                )?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Requeues a `RUNNING` or `SCHEDULED` job back to `SCHEDULED` at `next_run_at` without
    /// incrementing `fire_count`, `consecutive_failures`, or inserting a `wakeup_job_runs` row
    /// (used for transient slow-slot contention, `TelemetryBudget` shedding, or `workflowDailyRunsCap` deferral).
    pub fn requeue_wakeup_job(
        &self,
        job_id: &str,
        next_run_at: i64,
        now_ts: i64,
    ) -> Result<(), MemoryError> {
        let conn = self.lock_conn();
        conn.execute(
            "UPDATE wakeup_jobs
             SET status = 'SCHEDULED', run_at = ?1, updated_at = ?2
             WHERE job_id = ?3 AND status IN ('RUNNING', 'SCHEDULED')",
            params![next_run_at, now_ts, job_id],
        )?;
        Ok(())
    }

    /// Cancels a scheduled workflow/job by `job_id` or `short_id` strictly within `scope`.
    pub fn cancel_wakeup_job(
        &self,
        scope: &ActiveScope,
        id_or_short: &str,
        now_ts: i64,
    ) -> Result<bool, MemoryError> {
        let key = scope.to_key();
        let needle = id_or_short.trim();
        if needle.is_empty() {
            return Ok(false);
        }
        let conn = self.lock_conn();
        let updated = conn.execute(
            "UPDATE wakeup_jobs
             SET status = 'CANCELLED', updated_at = ?1
             WHERE scope = ?2
               AND status IN ('SCHEDULED', 'RUNNING')
               AND (job_id = ?3 OR lower(short_id) = lower(?3))",
            params![now_ts, key, needle],
        )?;
        Ok(updated > 0)
    }

    /// Counts currently active (`SCHEDULED` or `RUNNING`) `AgentWorkflow` jobs for `scope`.
    pub fn count_active_workflows(&self, scope: &ActiveScope) -> Result<usize, MemoryError> {
        let conn = self.lock_conn();
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM wakeup_jobs
             WHERE scope = ?1 AND kind = 'AgentWorkflow' AND status IN ('SCHEDULED', 'RUNNING')",
            params![scope.to_key()],
            |r| r.get(0),
        )?;
        Ok(count.max(0) as usize)
    }

    /// Counts exact `AgentWorkflow` executions fired across all scopes within the last 24 hours
    /// (enforcing `workflowDailyRunsCap = 24`).
    pub fn count_daily_workflow_runs(&self, now_ts: i64) -> Result<usize, MemoryError> {
        let cutoff = now_ts.saturating_sub(24 * 60 * 60 * 1000);
        let conn = self.lock_conn();
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM wakeup_job_runs
             WHERE kind = 'AgentWorkflow' AND fired_at >= ?1",
            params![cutoff],
            |r| r.get(0),
        )?;
        Ok(count.max(0) as usize)
    }

    /// Lists wakeup jobs for a scope/kind/status.
    pub fn list_wakeup_jobs(
        &self,
        scope: Option<&str>,
        kind: Option<WakeupJobKind>,
        status: Option<&str>,
        limit: usize,
    ) -> Result<Vec<WakeupJobRow>, MemoryError> {
        let conn = self.lock_conn();
        list_wakeup_jobs_conn(&conn, scope, kind, status, limit)
    }

    /// Prunes old terminal internal maintenance/proactive wakeup jobs (`COMPLETED`/`FAILED`/`CANCELLED`)
    /// and their corresponding `wakeup_job_runs` rows older than `older_than_ms` so high-frequency
    /// periodic ticks do not grow `wakeup_jobs` unboundedly. User reminders & workflows are untouched.
    pub fn prune_completed_system_wakeup_jobs(
        &self,
        older_than_ms: i64,
        limit: usize,
    ) -> Result<usize, MemoryError> {
        let lim = limit.clamp(1, 5_000) as i64;
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        let deleted_jobs = tx.execute(
            "DELETE FROM wakeup_jobs
             WHERE job_id IN (
                 SELECT job_id FROM wakeup_jobs
                 WHERE kind IN ('OfflineMaintenance', 'ProactiveCheckin', 'ProactiveFollowup')
                   AND status IN ('COMPLETED', 'FAILED', 'CANCELLED')
                   AND updated_at < ?1
                 ORDER BY updated_at ASC
                 LIMIT ?2
             )",
            params![older_than_ms, lim],
        )?;
        tx.execute(
            "DELETE FROM wakeup_job_runs
             WHERE run_id IN (
                 SELECT run_id FROM wakeup_job_runs
                 WHERE kind IN ('OfflineMaintenance', 'ProactiveCheckin', 'ProactiveFollowup')
                   AND fired_at < ?1
                 ORDER BY fired_at ASC
                 LIMIT ?2
             )",
            params![older_than_ms, lim],
        )?;
        tx.commit()?;
        Ok(deleted_jobs)
    }
}
