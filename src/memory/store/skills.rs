//! SQLite Persistence for Declarative `SKILL.md` Metrics & Taint-Safe $\text{Mem}^p$ Trajectories
//! (RFC-0005 §5.2).
//!
//! Security & Anti-Poisoning Guarantees:
//! - Only `PlannerStrong` trajectories with `status = 'COMPLETED'`, `tool_count >= 2`,
//!   `taint_flags == 0` (`TaintFlags::CLEAN`), and `had_negative_followup == 0` are eligible
//!   for background distillation into `CANDIDATE` skills.
//! - Auto-promotion `CANDIDATE -> ACTIVE` requires `scope_key.starts_with("private/") &&
//!   source_taint_flags == 0 && clean_validations >= 3`; group skills NEVER auto-promote
//!   and require explicit Owner WebUI approval (`apply_skill_admin_action`).
//! - `origin = 'manual'` skills are strictly immutable at runtime.
//! - Drift auto-deprecation: `ACTIVE` distilled skills with `uses >= 4` and `failures * 2 >= uses`
//!   automatically transition to `DEPRECATED`.
//! - Atomic `tombstone_recall` deletes matching `skill_trajectories` and `origin = 'distilled'`
//!   `skill_metrics` rows and returns disk `SKILL.md` paths for immediate unlinking.

use super::{MemoryError, ScopedMemoryStore};
use crate::core::types::ActiveScope;
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillOrigin {
    Manual,
    Distilled,
}

impl SkillOrigin {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Distilled => "distilled",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "manual" => Some(Self::Manual),
            "distilled" => Some(Self::Distilled),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SkillStatus {
    Candidate,
    Active,
    Deprecated,
    Rejected,
}

impl SkillStatus {
    pub fn as_db_str(self) -> &'static str {
        match self {
            Self::Candidate => "CANDIDATE",
            Self::Active => "ACTIVE",
            Self::Deprecated => "DEPRECATED",
            Self::Rejected => "REJECTED",
        }
    }

    pub fn as_yaml_str(self) -> &'static str {
        match self {
            Self::Candidate => "candidate",
            Self::Active => "active",
            Self::Deprecated => "deprecated",
            Self::Rejected => "rejected",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "candidate" => Some(Self::Candidate),
            "active" => Some(Self::Active),
            "deprecated" => Some(Self::Deprecated),
            "rejected" => Some(Self::Rejected),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkillMetricRow {
    pub slug: String,
    pub status: SkillStatus,
    pub origin: SkillOrigin,
    pub scope_key: String,
    pub source_taint_flags: u16,
    pub clean_validations: u32,
    pub uses: u32,
    pub successes: u32,
    pub failures: u32,
    pub source_event_ids: Vec<String>,
    pub file_path: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkillTrajectoryRow {
    pub trajectory_id: String,
    pub scope: String,
    pub run_id: String,
    pub goal: String,
    pub tools: Vec<String>,
    pub tool_count: usize,
    pub final_summary: String,
    pub tier: String,
    pub taint_flags: u16,
    pub status: String,
    pub had_negative_followup: bool,
    pub distilled_slug: Option<String>,
    pub source_event_ids: Vec<String>,
    pub created_at: i64,
}

#[derive(Debug, Clone)]
pub struct NewSkillTrajectory {
    pub scope: ActiveScope,
    pub run_id: String,
    pub goal: String,
    pub tools: Vec<String>,
    pub final_summary: String,
    pub tier: String,
    pub taint_flags: u16,
    pub status: String,
    pub had_negative_followup: bool,
    pub source_event_ids: Vec<String>,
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
        let recalled: i64 = conn.query_row(
            "SELECT EXISTS(
               SELECT 1 FROM events WHERE scope = ?1 AND event_id = ?2 AND recalled_at IS NOT NULL
             ) OR EXISTS(
               SELECT 1 FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2
             )",
            params![scope_key, trimmed],
            |r| r.get(0),
        )?;
        if recalled != 0 {
            return Ok(true);
        }
    }
    Ok(false)
}

fn metric_from_row(r: &rusqlite::Row<'_>) -> Result<SkillMetricRow, rusqlite::Error> {
    let status_raw: String = r.get(1)?;
    let origin_raw: String = r.get(2)?;
    let src_json: String = r.get(9)?;
    let source_event_ids: Vec<String> = serde_json::from_str(&src_json).unwrap_or_default();
    Ok(SkillMetricRow {
        slug: r.get(0)?,
        status: SkillStatus::parse(&status_raw).unwrap_or(SkillStatus::Candidate),
        origin: SkillOrigin::parse(&origin_raw).unwrap_or(SkillOrigin::Distilled),
        scope_key: r.get(3)?,
        source_taint_flags: r.get::<_, i64>(4)?.clamp(0, u16::MAX as i64) as u16,
        clean_validations: r.get::<_, i64>(5)?.max(0) as u32,
        uses: r.get::<_, i64>(6)?.max(0) as u32,
        successes: r.get::<_, i64>(7)?.max(0) as u32,
        failures: r.get::<_, i64>(8)?.max(0) as u32,
        source_event_ids,
        file_path: r.get(10)?,
        created_at: r.get(11)?,
        updated_at: r.get(12)?,
    })
}

fn trajectory_from_row(r: &rusqlite::Row<'_>) -> Result<SkillTrajectoryRow, rusqlite::Error> {
    let tools_json: String = r.get(4)?;
    let tools: Vec<String> = serde_json::from_str(&tools_json).unwrap_or_default();
    let src_json: String = r.get(12)?;
    let source_event_ids: Vec<String> = serde_json::from_str(&src_json).unwrap_or_default();
    Ok(SkillTrajectoryRow {
        trajectory_id: r.get(0)?,
        scope: r.get(1)?,
        run_id: r.get(2)?,
        goal: r.get(3)?,
        tools,
        tool_count: r.get::<_, i64>(5)?.max(0) as usize,
        final_summary: r.get(6)?,
        tier: r.get(7)?,
        taint_flags: r.get::<_, i64>(8)?.clamp(0, u16::MAX as i64) as u16,
        status: r.get(9)?,
        had_negative_followup: r.get::<_, i64>(10)? != 0,
        distilled_slug: r.get(11)?,
        source_event_ids,
        created_at: r.get(13)?,
    })
}

/// Read-pool helper listing `skill_metrics` rows with optional scope/status filters.
pub(in crate::memory) fn list_skill_metrics_conn(
    conn: &Connection,
    scope_filter: Option<&str>,
    status_filter: Option<&str>,
    limit: usize,
) -> Result<Vec<SkillMetricRow>, MemoryError> {
    let lim = limit.clamp(1, 1000) as i64;
    let mut out = Vec::new();
    match (scope_filter, status_filter) {
        (Some(sc), Some(st)) => {
            let mut stmt = conn.prepare(
                "SELECT slug, status, origin, scope_key, source_taint_flags, clean_validations,
                        uses, successes, failures, source_event_ids_json, file_path, created_at, updated_at
                 FROM skill_metrics
                 WHERE scope_key = ?1 AND status = ?2
                 ORDER BY updated_at DESC LIMIT ?3",
            )?;
            for row in stmt.query_map(params![sc, st, lim], metric_from_row)? {
                out.push(row?);
            }
        }
        (Some(sc), None) => {
            let mut stmt = conn.prepare(
                "SELECT slug, status, origin, scope_key, source_taint_flags, clean_validations,
                        uses, successes, failures, source_event_ids_json, file_path, created_at, updated_at
                 FROM skill_metrics
                 WHERE scope_key = ?1
                 ORDER BY updated_at DESC LIMIT ?2",
            )?;
            for row in stmt.query_map(params![sc, lim], metric_from_row)? {
                out.push(row?);
            }
        }
        (None, Some(st)) => {
            let mut stmt = conn.prepare(
                "SELECT slug, status, origin, scope_key, source_taint_flags, clean_validations,
                        uses, successes, failures, source_event_ids_json, file_path, created_at, updated_at
                 FROM skill_metrics
                 WHERE status = ?1
                 ORDER BY updated_at DESC LIMIT ?2",
            )?;
            for row in stmt.query_map(params![st, lim], metric_from_row)? {
                out.push(row?);
            }
        }
        (None, None) => {
            let mut stmt = conn.prepare(
                "SELECT slug, status, origin, scope_key, source_taint_flags, clean_validations,
                        uses, successes, failures, source_event_ids_json, file_path, created_at, updated_at
                 FROM skill_metrics
                 ORDER BY updated_at DESC LIMIT ?1",
            )?;
            for row in stmt.query_map(params![lim], metric_from_row)? {
                out.push(row?);
            }
        }
    }
    Ok(out)
}

/// Atomically deletes any `skill_trajectories` and `origin = 'distilled'` `skill_metrics` rows
/// referencing `recalled_event_id` in `scope_key`, returning disk `SKILL.md` paths to unlink.
/// Strictly NEVER touches `origin = 'manual'` rows.
pub(super) fn purge_skills_and_trajectories_for_recalled_event_in_tx(
    tx: &Transaction<'_>,
    scope_key: &str,
    recalled_event_id: &str,
) -> Result<Vec<String>, rusqlite::Error> {
    let mut traj_stmt = tx.prepare(
        "SELECT trajectory_id, source_event_ids_json FROM skill_trajectories WHERE scope = ?1",
    )?;
    let traj_rows: Vec<(String, String)> = traj_stmt
        .query_map(params![scope_key], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<Result<Vec<_>, _>>()?;
    drop(traj_stmt);
    for (tid, src_json) in traj_rows {
        let srcs: Vec<String> = serde_json::from_str(&src_json).unwrap_or_default();
        if srcs.iter().any(|s| s == recalled_event_id) {
            tx.execute(
                "DELETE FROM skill_trajectories WHERE trajectory_id = ?1",
                params![tid],
            )?;
        }
    }

    let mut sk_stmt = tx.prepare(
        "SELECT slug, file_path, source_event_ids_json
         FROM skill_metrics
         WHERE scope_key = ?1 AND origin = 'distilled'",
    )?;
    let sk_rows: Vec<(String, String, String)> = sk_stmt
        .query_map(params![scope_key], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(sk_stmt);

    let mut unlink_paths = Vec::new();
    for (slug, file_path, src_json) in sk_rows {
        let srcs: Vec<String> = serde_json::from_str(&src_json).unwrap_or_default();
        if srcs.iter().any(|s| s == recalled_event_id) {
            tx.execute("DELETE FROM skill_metrics WHERE slug = ?1", params![slug])?;
            if !file_path.trim().is_empty() {
                unlink_paths.push(file_path);
            }
        }
    }
    Ok(unlink_paths)
}

impl ScopedMemoryStore {
    /// Persists a `SlowWorker` execution trajectory for asynchronous $\text{Mem}^p$ distillation,
    /// enforcing in-flight recall guard inside the SQLite transaction.
    pub fn record_skill_trajectory(
        &self,
        input: &NewSkillTrajectory,
        now_ts: i64,
    ) -> Result<Option<String>, MemoryError> {
        let scope_key = input.scope.to_key();
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        if any_source_recalled_in_conn(&tx, &scope_key, &input.source_event_ids)? {
            tx.rollback()?;
            return Ok(None);
        }
        let traj_id = format!("traj-{}", Uuid::new_v4());
        let tools_json = serde_json::to_string(&input.tools).unwrap_or_else(|_| "[]".to_string());
        let src_json =
            serde_json::to_string(&input.source_event_ids).unwrap_or_else(|_| "[]".to_string());
        let status = match input.status.as_str() {
            "COMPLETED" | "FAILED" | "CANCELLED" => input.status.as_str(),
            _ => "FAILED",
        };
        tx.execute(
            "INSERT INTO skill_trajectories (
               trajectory_id, scope, run_id, goal, tools_json, tool_count, final_summary,
               tier, taint_flags, status, had_negative_followup, distilled_slug,
               source_event_ids_json, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, NULL, ?12, ?13)",
            params![
                traj_id,
                scope_key,
                input.run_id,
                input.goal.chars().take(600).collect::<String>(),
                tools_json,
                input.tools.len() as i64,
                input.final_summary.chars().take(1_200).collect::<String>(),
                input.tier,
                input.taint_flags as i64,
                status,
                if input.had_negative_followup { 1 } else { 0 },
                src_json,
                now_ts,
            ],
        )?;
        tx.commit()?;
        Ok(Some(traj_id))
    }

    /// Marks the most recent undistilled trajectory in `scope` as having received a negative user
    /// follow-up correction, permanently blocking it from automated skill distillation!
    pub fn mark_recent_trajectory_negative_followup(
        &self,
        scope: &ActiveScope,
        since_ts: i64,
    ) -> Result<usize, MemoryError> {
        let conn = self.lock_conn();
        let updated = conn.execute(
            "UPDATE skill_trajectories
             SET had_negative_followup = 1
             WHERE scope = ?1 AND created_at >= ?2 AND distilled_slug IS NULL",
            params![scope.to_key(), since_ts],
        )?;
        Ok(updated)
    }

    /// Lists undistilled trajectories strictly meeting RFC-0005 §5.2 anti-poisoning criteria:
    /// `tier == 'planner_strong'`, `status == 'COMPLETED'`, `tool_count >= 2`,
    /// `taint_flags == 0` (`CLEAN`), and `had_negative_followup == 0`.
    pub fn list_eligible_clean_trajectories(
        &self,
        limit: usize,
    ) -> Result<Vec<SkillTrajectoryRow>, MemoryError> {
        let lim = limit.clamp(1, 32) as i64;
        let conn = self.lock_conn();
        let mut stmt = conn.prepare(
            "SELECT trajectory_id, scope, run_id, goal, tools_json, tool_count, final_summary,
                    tier, taint_flags, status, had_negative_followup, distilled_slug,
                    source_event_ids_json, created_at
             FROM skill_trajectories
             WHERE status = 'COMPLETED'
               AND tier = 'planner_strong'
               AND tool_count >= 2
               AND taint_flags = 0
               AND had_negative_followup = 0
               AND distilled_slug IS NULL
             ORDER BY created_at ASC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![lim], trajectory_from_row)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Marks an undistilled trajectory with a terminal `distilled_slug` label without mutating
    /// any `skill_metrics` row (e.g. when an existing `ACTIVE` or `REJECTED` skill is preserved).
    pub fn mark_trajectory_distilled(
        &self,
        trajectory_id: &str,
        distilled_slug: &str,
    ) -> Result<(), MemoryError> {
        let conn = self.lock_conn();
        conn.execute(
            "UPDATE skill_trajectories SET distilled_slug = ?1 WHERE trajectory_id = ?2",
            params![distilled_slug, trajectory_id],
        )?;
        Ok(())
    }

    /// Records a newly distilled `CANDIDATE` skill in `skill_metrics` (never auto-promoting on first
    /// run, never overwriting `manual`, `ACTIVE`, or `REJECTED` skills, and enforcing strict 1:1
    /// `scope_key` ownership so cross-scope slug collisions cannot merge validations or evade recall).
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_distilled_skill_candidate(
        &self,
        slug: &str,
        scope: &ActiveScope,
        trajectory_id: &str,
        source_taint_flags: u16,
        source_event_ids: &[String],
        file_path: &str,
        now_ts: i64,
    ) -> Result<Option<SkillMetricRow>, MemoryError> {
        if source_taint_flags != 0 {
            return Err(MemoryError::PolicyViolation(
                "cannot distill skill from tainted trajectory (taint_flags != CLEAN)".to_string(),
            ));
        }
        let scope_key = scope.to_key();
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        if any_source_recalled_in_conn(&tx, &scope_key, source_event_ids)? {
            tx.rollback()?;
            return Ok(None);
        }
        let existing: Option<(String, String, String, i64, String)> = tx
            .query_row(
                "SELECT origin, status, scope_key, clean_validations, source_event_ids_json
                 FROM skill_metrics WHERE slug = ?1",
                params![slug],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;
        if let Some((orig, prev_status, existing_scope, prev_clean, prev_src_json)) = existing {
            if orig == "manual" {
                tx.rollback()?;
                return Err(MemoryError::PolicyViolation(format!(
                    "refusing to overwrite read-only manual skill `{slug}`"
                )));
            }
            if existing_scope != scope_key {
                tx.rollback()?;
                return Err(MemoryError::PolicyViolation(format!(
                    "distilled skill `{slug}` already belongs to scope `{existing_scope}` and cannot merge with `{scope_key}`"
                )));
            }
            if prev_status == "REJECTED" || prev_status == "DEPRECATED" {
                tx.rollback()?;
                return Err(MemoryError::PolicyViolation(format!(
                    "distilled skill `{slug}` is `{prev_status}` and cannot be silently overwritten"
                )));
            }
            if prev_status == "ACTIVE" {
                // Never overwrite an already-ACTIVE skill's file_path or bypass promotion gate!
                tx.execute(
                    "UPDATE skill_trajectories SET distilled_slug = ?1 WHERE trajectory_id = ?2",
                    params![slug, trajectory_id],
                )?;
                let row = tx.query_row(
                    "SELECT slug, status, origin, scope_key, source_taint_flags, clean_validations,
                            uses, successes, failures, source_event_ids_json, file_path, created_at, updated_at
                     FROM skill_metrics WHERE slug = ?1",
                    params![slug],
                    metric_from_row,
                )?;
                tx.commit()?;
                return Ok(Some(row));
            }
            let mut merged_src: Vec<String> =
                serde_json::from_str(&prev_src_json).unwrap_or_default();
            for s in source_event_ids {
                if !merged_src.contains(s) {
                    merged_src.push(s.clone());
                }
            }
            let merged_json = serde_json::to_string(&merged_src).unwrap_or_else(|_| "[]".into());
            let next_clean = prev_clean.saturating_add(1);
            // Auto-promotion gate (RFC-0005 §5.2): private/* ONLY, taint==CLEAN, >=3 clean validations!
            let next_status = if prev_status == "CANDIDATE"
                && scope_key.starts_with("private/")
                && next_clean >= 3
            {
                "ACTIVE"
            } else {
                prev_status.as_str()
            };
            tx.execute(
                "UPDATE skill_metrics
                 SET status = ?1,
                     clean_validations = ?2,
                     source_event_ids_json = ?3,
                     file_path = ?4,
                     updated_at = ?5
                 WHERE slug = ?6",
                params![
                    next_status,
                    next_clean,
                    merged_json,
                    file_path,
                    now_ts,
                    slug
                ],
            )?;
        } else {
            let src_json =
                serde_json::to_string(source_event_ids).unwrap_or_else(|_| "[]".to_string());
            tx.execute(
                "INSERT INTO skill_metrics (
                   slug, status, origin, scope_key, source_taint_flags, clean_validations,
                   uses, successes, failures, source_event_ids_json, file_path, created_at, updated_at
                 ) VALUES (?1, 'CANDIDATE', 'distilled', ?2, 0, 1, 0, 0, 0, ?3, ?4, ?5, ?5)",
                params![slug, scope_key, src_json, file_path, now_ts],
            )?;
        }
        tx.execute(
            "UPDATE skill_trajectories SET distilled_slug = ?1 WHERE trajectory_id = ?2",
            params![slug, trajectory_id],
        )?;
        let row = tx.query_row(
            "SELECT slug, status, origin, scope_key, source_taint_flags, clean_validations,
                    uses, successes, failures, source_event_ids_json, file_path, created_at, updated_at
             FROM skill_metrics WHERE slug = ?1",
            params![slug],
            metric_from_row,
        )?;
        tx.commit()?;
        Ok(Some(row))
    }

    /// Records an additional clean validation for a `CANDIDATE` skill, auto-promoting to `ACTIVE`
    /// ONLY when `scope` is `private/*`, `taint_flags == 0`, `source_taint_flags == 0`,
    /// zero source events were recalled, and `clean_validations >= 3` (RFC-0005 §5.2).
    pub fn record_skill_clean_validation(
        &self,
        slug: &str,
        scope: &ActiveScope,
        taint_flags: u16,
        now_ts: i64,
    ) -> Result<Option<SkillMetricRow>, MemoryError> {
        if taint_flags != 0 {
            return Err(MemoryError::PolicyViolation(
                "cannot validate or promote skill from tainted run (taint_flags != CLEAN)"
                    .to_string(),
            ));
        }
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        let row = tx
            .query_row(
                "SELECT slug, status, origin, scope_key, source_taint_flags, clean_validations,
                        uses, successes, failures, source_event_ids_json, file_path, created_at, updated_at
                 FROM skill_metrics WHERE slug = ?1",
                params![slug],
                metric_from_row,
            )
            .optional()?;
        let Some(mut rec) = row else {
            tx.rollback()?;
            return Ok(None);
        };
        if rec.origin == SkillOrigin::Manual {
            tx.rollback()?;
            return Ok(Some(rec));
        }
        if rec.source_taint_flags != 0 {
            tx.rollback()?;
            return Err(MemoryError::PolicyViolation(format!(
                "skill `{slug}` carries non-zero source taint and cannot auto-promote"
            )));
        }
        if any_source_recalled_in_conn(&tx, &rec.scope_key, &rec.source_event_ids)? {
            tx.rollback()?;
            return Ok(None);
        }
        rec.clean_validations = rec.clean_validations.saturating_add(1);
        if rec.status == SkillStatus::Candidate
            && scope.is_private()
            && rec.scope_key.starts_with("private/")
            && rec.clean_validations >= 3
        {
            rec.status = SkillStatus::Active;
        }
        tx.execute(
            "UPDATE skill_metrics
             SET status = ?1, clean_validations = ?2, updated_at = ?3
             WHERE slug = ?4",
            params![
                rec.status.as_db_str(),
                rec.clean_validations as i64,
                now_ts,
                slug
            ],
        )?;
        rec.updated_at = now_ts;
        tx.commit()?;
        Ok(Some(rec))
    }

    /// Explicit Owner WebUI admin action (`"promote" | "deprecate" | "reject"`) on a distilled skill.
    /// Strictly refuses mutations to `origin = 'manual'` skills.
    pub fn apply_skill_admin_action(
        &self,
        slug: &str,
        action: &str,
        now_ts: i64,
    ) -> Result<SkillMetricRow, MemoryError> {
        let next_status = match action.trim().to_ascii_lowercase().as_str() {
            "promote" | "approve" | "activate" => SkillStatus::Active,
            "deprecate" => SkillStatus::Deprecated,
            "reject" => SkillStatus::Rejected,
            other => {
                return Err(MemoryError::PolicyViolation(format!(
                    "unsupported skill action `{other}`"
                )));
            }
        };
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        let Some(mut rec) = tx
            .query_row(
                "SELECT slug, status, origin, scope_key, source_taint_flags, clean_validations,
                        uses, successes, failures, source_event_ids_json, file_path, created_at, updated_at
                 FROM skill_metrics WHERE slug = ?1",
                params![slug],
                metric_from_row,
            )
            .optional()?
        else {
            tx.rollback()?;
            return Err(MemoryError::PolicyViolation(format!(
                "skill `{slug}` not found in skill_metrics"
            )));
        };
        if rec.origin == SkillOrigin::Manual {
            tx.rollback()?;
            return Err(MemoryError::PolicyViolation(format!(
                "manual skill `{slug}` is hard read-only at runtime"
            )));
        }
        if next_status == SkillStatus::Active
            && any_source_recalled_in_conn(&tx, &rec.scope_key, &rec.source_event_ids)?
        {
            tx.rollback()?;
            return Err(MemoryError::PolicyViolation(format!(
                "skill `{slug}` cannot be promoted: a source event was recalled"
            )));
        }
        tx.execute(
            "UPDATE skill_metrics SET status = ?1, updated_at = ?2 WHERE slug = ?3",
            params![next_status.as_db_str(), now_ts, slug],
        )?;
        rec.status = next_status;
        rec.updated_at = now_ts;
        tx.commit()?;
        Ok(rec)
    }

    /// Records a skill execution outcome `(uses, successes, failures)` and automatically deprecates
    /// drifting `ACTIVE` distilled skills once `uses >= 4` and failure rate `>= 50%`.
    /// Returns `Ok(true)` if this call triggered automatic deprecation.
    pub fn record_skill_outcome(
        &self,
        slug: &str,
        success: bool,
        now_ts: i64,
    ) -> Result<bool, MemoryError> {
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        let Some(rec) = tx
            .query_row(
                "SELECT slug, status, origin, scope_key, source_taint_flags, clean_validations,
                        uses, successes, failures, source_event_ids_json, file_path, created_at, updated_at
                 FROM skill_metrics WHERE slug = ?1",
                params![slug],
                metric_from_row,
            )
            .optional()?
        else {
            tx.rollback()?;
            return Ok(false);
        };
        let uses = rec.uses.saturating_add(1);
        let successes = rec.successes.saturating_add(u32::from(success));
        let failures = rec.failures.saturating_add(u32::from(!success));
        let deprecate_now = rec.origin == SkillOrigin::Distilled
            && rec.status == SkillStatus::Active
            && uses >= 4
            && failures.saturating_mul(2) >= uses;
        let next_status = if deprecate_now {
            SkillStatus::Deprecated
        } else {
            rec.status
        };
        tx.execute(
            "UPDATE skill_metrics
             SET status = ?1, uses = ?2, successes = ?3, failures = ?4, updated_at = ?5
             WHERE slug = ?6",
            params![
                next_status.as_db_str(),
                uses as i64,
                successes as i64,
                failures as i64,
                now_ts,
                slug,
            ],
        )?;
        tx.commit()?;
        Ok(deprecate_now)
    }

    pub fn get_skill_metric(&self, slug: &str) -> Result<Option<SkillMetricRow>, MemoryError> {
        let conn = self.lock_conn();
        let row = conn
            .query_row(
                "SELECT slug, status, origin, scope_key, source_taint_flags, clean_validations,
                        uses, successes, failures, source_event_ids_json, file_path, created_at, updated_at
                 FROM skill_metrics WHERE slug = ?1",
                params![slug],
                metric_from_row,
            )
            .optional()?;
        Ok(row)
    }

    pub fn list_skill_metrics(
        &self,
        scope_filter: Option<&str>,
        status_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SkillMetricRow>, MemoryError> {
        let conn = self.lock_conn();
        list_skill_metrics_conn(&conn, scope_filter, status_filter, limit)
    }
}
