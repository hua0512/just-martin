//! Quorum-Guarded Group Expression Cues (`scope_expressions`, RFC-0005 §6.3).
//!
//! Hard Invariants:
//! - Strictly `group/*` scopes ONLY (`private/*` unconditionally rejected).
//! - Quorum Firewall: promotes `'CANDIDATE'` -> `'ACTIVE'` ONLY when `distinct_speakers >= 3`
//!   AND `obs_count >= 4` backed strictly by non-recalled, non-forwarded, `>= Member` events
//!   in the same scope.
//! - PII / Name / Policy Scrub: unconditionally rejects emails, phone numbers, URLs, `@mentions`,
//!   member aliases, per-scope `forbiddenTerms`, secrets/canaries, and prompt-override directives.
//! - Atomic Recall Cascade: `scrub_expressions_for_event_in_conn` runs inside `tombstone_recall`
//!   to delete recalled sightings, purge zero-sighting non-pinned rows, and demote non-pinned
//!   `ACTIVE` rows that drop below quorum (`distinct_speakers < 3 || obs_count < 4`).
//! - Zero Zone 1 / Soul Mutation: emits at most `3` compact lines totaling `<= 180` chars inside
//!   **Zone 4** `<group_expression_cues>`.

use crate::harness::firewall::escape_xml_text;
use crate::memory::store::MemoryError;
use crate::persona::is_persona_override_directive;
use crate::skills::contains_outbound_secret_or_canary;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub const EXPR_QUORUM_MIN_SPEAKERS: i64 = 3;
pub const EXPR_QUORUM_MIN_OBS: i64 = 4;
pub const EXPR_MAX_ZONE4_LINES: usize = 3;
pub const EXPR_MAX_ZONE4_CHARS: usize = 180;
pub const EXPR_MAX_SITUATION_CHARS: usize = 48;
pub const EXPR_MAX_STYLE_CUE_CHARS: usize = 48;

/// Lifecycle state of a discovered group expression cue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ExpressionStatus {
    Candidate,
    Active,
    Pinned,
    Rejected,
}

impl ExpressionStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Candidate => "CANDIDATE",
            Self::Active => "ACTIVE",
            Self::Pinned => "PINNED",
            Self::Rejected => "REJECTED",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "CANDIDATE" => Some(Self::Candidate),
            "ACTIVE" => Some(Self::Active),
            "PINNED" => Some(Self::Pinned),
            "REJECTED" => Some(Self::Rejected),
            _ => None,
        }
    }
}

/// Persisted row from `scope_expressions`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScopeExpressionRow {
    pub expr_id: i64,
    pub scope: String,
    pub situation: String,
    pub style_cue: String,
    pub style_norm: String,
    pub status: String,
    pub obs_count: i64,
    pub distinct_speakers: i64,
    pub created_at: i64,
    pub updated_at: i64,
}

/// Structured expression cue emitted during offline Dreaming Pass 2 (`group/*` only).
#[derive(Debug, Clone, Deserialize)]
pub struct ExpressionCueCandidate {
    pub situation: String,
    pub style_cue: String,
    #[serde(default)]
    pub evidence_seqs: Vec<i64>,
}

/// Summary of an expression-cue ingestion batch.
#[derive(Debug, Clone, Default)]
pub struct ExpressionApplySummary {
    pub accepted: usize,
    pub promoted: usize,
    pub rejected: usize,
}

/// Normalizes a style cue for deduplication (`lowercase`, collapsed whitespace).
pub fn normalize_expression_cue(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

/// Rejects PII (emails, phone numbers, URLs), `@mentions`, member names/aliases, forbidden terms,
/// secrets/canaries, and prompt-override directives.
pub fn is_safe_expression_text(
    text: &str,
    forbidden_terms: &[String],
    blocked_names: &HashSet<String>,
) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.contains('\n')
        || trimmed.contains('\r')
        || trimmed.contains('<')
        || trimmed.contains('>')
    {
        return false;
    }
    if contains_outbound_secret_or_canary(trimmed) || is_persona_override_directive(trimmed) {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    // Block URLs, emails, and @mentions.
    if lower.contains("http://")
        || lower.contains("https://")
        || lower.contains("www.")
        || lower.contains('@')
    {
        return false;
    }
    // Block phone-like digit sequences (>= 7 digits).
    let digit_count = trimmed.chars().filter(|c| c.is_ascii_digit()).count();
    if digit_count >= 7 {
        return false;
    }
    // Block scope forbidden terms.
    for term in forbidden_terms {
        let t = term.trim().to_ascii_lowercase();
        if !t.is_empty() && lower.contains(&t) {
            return false;
        }
    }
    // Block known member names / aliases (prevents leaking personal names into group style cues).
    for name in blocked_names {
        if name.chars().count() >= 2 && lower.contains(name) {
            return false;
        }
    }
    true
}

fn load_blocked_member_names_in_conn(
    conn: &Connection,
    scope_key: &str,
) -> Result<HashSet<String>, rusqlite::Error> {
    let mut blocked = HashSet::new();
    let mut st1 = conn.prepare(
        "SELECT DISTINCT actor_id, actor_name FROM events
         WHERE scope = ?1 AND event_type = 'message' AND recalled_at IS NULL
         ORDER BY seq DESC LIMIT 128",
    )?;
    for (aid, aname) in st1
        .query_map(params![scope_key], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?))
        })?
        .flatten()
    {
        let a = aid.trim().to_ascii_lowercase();
        if a.chars().count() >= 2 {
            blocked.insert(a);
        }
        if let Some(n) = aname {
            let nl = n.trim().to_ascii_lowercase();
            if nl.chars().count() >= 2 {
                blocked.insert(nl);
            }
        }
    }
    let mut st2 =
        conn.prepare("SELECT DISTINCT alias_norm FROM actor_aliases WHERE scope = ?1 LIMIT 256")?;
    for al in st2
        .query_map(params![scope_key], |r| r.get::<_, String>(0))?
        .flatten()
    {
        let trimmed = al.trim().to_ascii_lowercase();
        if trimmed.chars().count() >= 2 {
            blocked.insert(trimmed);
        }
    }
    Ok(blocked)
}

fn is_forwarded_payload_json(payload_json: &str) -> bool {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(payload_json) else {
        return false;
    };
    v.get("is_forwarded").and_then(|b| b.as_bool()) == Some(true)
        || v.get("forward_context").is_some_and(|fc| !fc.is_null())
        || v.get("forwardContext").is_some_and(|fc| !fc.is_null())
}

/// Ingests Dreaming Pass 2 `expression_cues` inside an existing SQLite transaction for a `group/*`
/// scope, enforcing quorum (`distinct_speakers >= 3`, `obs_count >= 4`), in-flight recall check,
/// and PII/name/forbidden-term scrubbing.
pub fn apply_dreaming_expression_cues_in_tx(
    tx: &rusqlite::Transaction<'_>,
    scope_key: &str,
    candidates: &[ExpressionCueCandidate],
    forbidden_terms: &[String],
    now_ts: i64,
) -> Result<ExpressionApplySummary, MemoryError> {
    let mut summary = ExpressionApplySummary::default();
    if !scope_key.starts_with("group/") || candidates.is_empty() {
        summary.rejected = candidates.len();
        return Ok(summary);
    }
    let blocked_names = load_blocked_member_names_in_conn(tx, scope_key)?;

    for cand in candidates.iter().take(12) {
        let situation: String = cand
            .situation
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(EXPR_MAX_SITUATION_CHARS)
            .collect();
        let style_cue: String = cand
            .style_cue
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(EXPR_MAX_STYLE_CUE_CHARS)
            .collect();
        if situation.is_empty()
            || style_cue.is_empty()
            || !is_safe_expression_text(&situation, forbidden_terms, &blocked_names)
            || !is_safe_expression_text(&style_cue, forbidden_terms, &blocked_names)
        {
            summary.rejected += 1;
            continue;
        }
        let style_norm = normalize_expression_cue(&style_cue);
        if style_norm.chars().count() < 2 {
            summary.rejected += 1;
            continue;
        }

        // Verify evidence_seqs strictly against non-recalled, non-forwarded, >= Member events!
        let mut verified_events: Vec<(String, i64, String, i64)> = Vec::new();
        for &seq in &cand.evidence_seqs {
            if seq <= 0 {
                continue;
            }
            let row: Option<(String, String, String, String, i64)> = tx
                .query_row(
                    "SELECT event_id, actor_id, trust_tier, payload_json, ts
                     FROM events
                     WHERE scope = ?1 AND seq = ?2 AND event_type = 'message' AND recalled_at IS NULL",
                    params![scope_key, seq],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                )
                .optional()?;
            let Some((eid, actor_id, trust_tier, payload_json, ts)) = row else {
                continue;
            };
            if !matches!(trust_tier.as_str(), "MEMBER" | "TRUSTED" | "OWNER") {
                continue;
            }
            if is_forwarded_payload_json(&payload_json) {
                continue;
            }
            if !verified_events.iter().any(|(e, _, _, _)| e == &eid) {
                verified_events.push((eid, seq, actor_id, ts));
            }
        }
        if verified_events.is_empty() {
            summary.rejected += 1;
            continue;
        }

        let existing: Option<(i64, String)> = tx
            .query_row(
                "SELECT expr_id, status FROM scope_expressions WHERE scope = ?1 AND style_norm = ?2",
                params![scope_key, style_norm],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;

        let (expr_id, prev_status) = if let Some((id, st)) = existing {
            if st == "REJECTED" {
                summary.rejected += 1;
                continue;
            }
            (id, st)
        } else {
            tx.execute(
                "INSERT INTO scope_expressions (
                   scope, situation, style_cue, style_norm, status,
                   obs_count, distinct_speakers, created_at, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, 'CANDIDATE', 0, 0, ?5, ?5)",
                params![scope_key, situation, style_cue, style_norm, now_ts],
            )?;
            (tx.last_insert_rowid(), "CANDIDATE".to_string())
        };

        for (eid, seq, actor_id, ts) in &verified_events {
            tx.execute(
                "INSERT OR IGNORE INTO scope_expression_sightings (expr_id, scope, event_id, event_seq, actor_id, ts)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![expr_id, scope_key, eid, seq, actor_id, ts],
            )?;
        }

        let (obs_count, distinct_speakers): (i64, i64) = tx.query_row(
            "SELECT COUNT(*), COUNT(DISTINCT actor_id)
             FROM scope_expression_sightings WHERE expr_id = ?1",
            params![expr_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;

        let next_status = if prev_status == "PINNED" {
            "PINNED"
        } else if obs_count >= EXPR_QUORUM_MIN_OBS && distinct_speakers >= EXPR_QUORUM_MIN_SPEAKERS
        {
            "ACTIVE"
        } else {
            "CANDIDATE"
        };

        tx.execute(
            "UPDATE scope_expressions
             SET obs_count = ?1, distinct_speakers = ?2, status = ?3, updated_at = ?4
             WHERE expr_id = ?5",
            params![obs_count, distinct_speakers, next_status, now_ts, expr_id],
        )?;
        summary.accepted += 1;
        if prev_status != "ACTIVE" && next_status == "ACTIVE" {
            summary.promoted += 1;
        }
    }
    Ok(summary)
}

/// Atomic recall rollback for `scope_expressions`: deletes recalled sightings, purges orphan
/// non-pinned rows (`obs_count == 0`), and demotes non-pinned `ACTIVE` rows that drop below
/// `distinct_speakers >= 3 && obs_count >= 4`.
pub fn scrub_expressions_for_event_in_conn(
    conn: &Connection,
    scope_key: &str,
    recalled_event_id: &str,
    now_ts: i64,
) -> Result<usize, rusqlite::Error> {
    let mut stmt = conn.prepare(
        "SELECT DISTINCT expr_id FROM scope_expression_sightings
         WHERE scope = ?1 AND event_id = ?2",
    )?;
    let affected: Vec<i64> = stmt
        .query_map(params![scope_key, recalled_event_id], |r| r.get(0))?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);
    if affected.is_empty() {
        return Ok(0);
    }

    conn.execute(
        "DELETE FROM scope_expression_sightings WHERE scope = ?1 AND event_id = ?2",
        params![scope_key, recalled_event_id],
    )?;

    let mut touched = 0usize;
    for expr_id in affected {
        let status_opt: Option<String> = conn
            .query_row(
                "SELECT status FROM scope_expressions WHERE expr_id = ?1",
                params![expr_id],
                |r| r.get(0),
            )
            .optional()?;
        let Some(status) = status_opt else {
            continue;
        };
        let (obs_count, distinct_speakers): (i64, i64) = conn.query_row(
            "SELECT COUNT(*), COUNT(DISTINCT actor_id)
             FROM scope_expression_sightings WHERE expr_id = ?1",
            params![expr_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        if obs_count == 0 && status != "PINNED" {
            conn.execute(
                "DELETE FROM scope_expressions WHERE expr_id = ?1",
                params![expr_id],
            )?;
            touched += 1;
        } else {
            let next_status = if status == "PINNED" || status == "REJECTED" {
                status.as_str()
            } else if obs_count >= EXPR_QUORUM_MIN_OBS
                && distinct_speakers >= EXPR_QUORUM_MIN_SPEAKERS
            {
                "ACTIVE"
            } else {
                "CANDIDATE"
            };
            conn.execute(
                "UPDATE scope_expressions
                 SET obs_count = ?1, distinct_speakers = ?2, status = ?3, updated_at = ?4
                 WHERE expr_id = ?5",
                params![obs_count, distinct_speakers, next_status, now_ts, expr_id],
            )?;
            touched += 1;
        }
    }
    Ok(touched)
}

fn expression_from_row(r: &rusqlite::Row<'_>) -> Result<ScopeExpressionRow, rusqlite::Error> {
    Ok(ScopeExpressionRow {
        expr_id: r.get(0)?,
        scope: r.get(1)?,
        situation: r.get(2)?,
        style_cue: r.get(3)?,
        style_norm: r.get(4)?,
        status: r.get(5)?,
        obs_count: r.get(6)?,
        distinct_speakers: r.get(7)?,
        created_at: r.get(8)?,
        updated_at: r.get(9)?,
    })
}

/// Lists `scope_expressions` rows (read-pool / WebUI helper).
pub fn list_scope_expressions_in_conn(
    conn: &Connection,
    scope_filter: Option<&str>,
    status_filter: Option<&str>,
    limit: usize,
) -> Result<Vec<ScopeExpressionRow>, rusqlite::Error> {
    let lim = limit.clamp(1, 200) as i64;
    let mut out = Vec::new();
    match (scope_filter, status_filter) {
        (Some(sc), Some(st)) => {
            let mut stmt = conn.prepare(
                "SELECT expr_id, scope, situation, style_cue, style_norm, status,
                        obs_count, distinct_speakers, created_at, updated_at
                 FROM scope_expressions
                 WHERE scope = ?1 AND status = ?2
                 ORDER BY CASE status WHEN 'PINNED' THEN 0 WHEN 'ACTIVE' THEN 1 ELSE 2 END,
                          obs_count DESC, updated_at DESC
                 LIMIT ?3",
            )?;
            for row in stmt.query_map(params![sc, st, lim], expression_from_row)? {
                out.push(row?);
            }
        }
        (Some(sc), None) => {
            let mut stmt = conn.prepare(
                "SELECT expr_id, scope, situation, style_cue, style_norm, status,
                        obs_count, distinct_speakers, created_at, updated_at
                 FROM scope_expressions
                 WHERE scope = ?1
                 ORDER BY CASE status WHEN 'PINNED' THEN 0 WHEN 'ACTIVE' THEN 1 ELSE 2 END,
                          obs_count DESC, updated_at DESC
                 LIMIT ?2",
            )?;
            for row in stmt.query_map(params![sc, lim], expression_from_row)? {
                out.push(row?);
            }
        }
        (None, Some(st)) => {
            let mut stmt = conn.prepare(
                "SELECT expr_id, scope, situation, style_cue, style_norm, status,
                        obs_count, distinct_speakers, created_at, updated_at
                 FROM scope_expressions
                 WHERE status = ?1
                 ORDER BY obs_count DESC, updated_at DESC
                 LIMIT ?2",
            )?;
            for row in stmt.query_map(params![st, lim], expression_from_row)? {
                out.push(row?);
            }
        }
        (None, None) => {
            let mut stmt = conn.prepare(
                "SELECT expr_id, scope, situation, style_cue, style_norm, status,
                        obs_count, distinct_speakers, created_at, updated_at
                 FROM scope_expressions
                 ORDER BY updated_at DESC
                 LIMIT ?1",
            )?;
            for row in stmt.query_map(params![lim], expression_from_row)? {
                out.push(row?);
            }
        }
    }
    Ok(out)
}

/// Loads top `ACTIVE` / `PINNED` group expression cues strictly for a `group/*` scope.
pub fn load_active_group_expressions_in_conn(
    conn: &Connection,
    scope_key: &str,
    limit: usize,
) -> Result<Vec<ScopeExpressionRow>, rusqlite::Error> {
    if !scope_key.starts_with("group/") {
        return Ok(Vec::new());
    }
    let lim = limit.clamp(1, EXPR_MAX_ZONE4_LINES) as i64;
    let mut stmt = conn.prepare(
        "SELECT expr_id, scope, situation, style_cue, style_norm, status,
                obs_count, distinct_speakers, created_at, updated_at
         FROM scope_expressions
         WHERE scope = ?1 AND status IN ('PINNED', 'ACTIVE')
         ORDER BY CASE status WHEN 'PINNED' THEN 0 ELSE 1 END,
                  obs_count DESC, updated_at DESC
         LIMIT ?2",
    )?;
    let rows = stmt
        .query_map(params![scope_key, lim], expression_from_row)?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// Renders at most `3` compact expression cue lines (`<= 180 chars` total inside
/// `<group_expression_cues>`) strictly for **Zone 4** (zero Zone 1 / `soul.md` mutation).
pub fn format_zone4_group_expression_cues(rows: &[ScopeExpressionRow]) -> Option<String> {
    if rows.is_empty() {
        return None;
    }
    let mut lines: Vec<String> = Vec::with_capacity(EXPR_MAX_ZONE4_LINES);
    let mut total_chars = 0usize;
    for r in rows.iter().take(EXPR_MAX_ZONE4_LINES) {
        let sit = escape_xml_text(r.situation.trim());
        let cue = escape_xml_text(r.style_cue.trim());
        if sit.is_empty() || cue.is_empty() {
            continue;
        }
        let line = format!("- {sit} -> {cue}");
        let add_len = line.chars().count() + usize::from(!lines.is_empty());
        if total_chars + add_len > EXPR_MAX_ZONE4_CHARS {
            break;
        }
        total_chars += add_len;
        lines.push(line);
    }
    if lines.is_empty() {
        return None;
    }
    Some(format!(
        "<group_expression_cues>\n{}\n</group_expression_cues>",
        lines.join("\n")
    ))
}

/// Fetches a single `scope_expressions` row directly by primary key `expr_id`.
pub fn get_scope_expression_in_conn(
    conn: &Connection,
    expr_id: i64,
) -> Result<Option<ScopeExpressionRow>, MemoryError> {
    conn.query_row(
        "SELECT expr_id, scope, situation, style_cue, style_norm, status,
                obs_count, distinct_speakers, created_at, updated_at
         FROM scope_expressions WHERE expr_id = ?1",
        params![expr_id],
        expression_from_row,
    )
    .optional()
    .map_err(Into::into)
}

/// WebUI / Admin curation action (`pin | approve | reject | edit`) for `scope_expressions`.
pub fn update_scope_expression_admin_in_conn(
    conn: &Connection,
    expr_id: i64,
    action: &str,
    new_situation: Option<&str>,
    new_style_cue: Option<&str>,
    forbidden_terms: &[String],
    now_ts: i64,
) -> Result<Option<ScopeExpressionRow>, MemoryError> {
    let Some(mut row) = get_scope_expression_in_conn(conn, expr_id)? else {
        return Ok(None);
    };
    let act_norm = action.trim().to_ascii_lowercase();
    let next_status = match act_norm.as_str() {
        "pin" => "PINNED",
        "approve" | "activate" => "ACTIVE",
        "reject" => "REJECTED",
        "edit" => row.status.as_str(),
        other => {
            return Err(MemoryError::PolicyViolation(format!(
                "unsupported expression action `{other}`"
            )));
        }
    };
    let blocked_names = load_blocked_member_names_in_conn(conn, &row.scope)?;
    let mut edited_fields = false;
    if let Some(sit) = new_situation.map(str::trim).filter(|s| !s.is_empty()) {
        row.situation = sit.chars().take(EXPR_MAX_SITUATION_CHARS).collect();
        edited_fields = true;
    }
    if let Some(cue) = new_style_cue.map(str::trim).filter(|s| !s.is_empty()) {
        row.style_cue = cue.chars().take(EXPR_MAX_STYLE_CUE_CHARS).collect();
        row.style_norm = normalize_expression_cue(&row.style_cue);
        edited_fields = true;
    }
    if row.style_norm.chars().count() < 2 {
        return Err(MemoryError::PolicyViolation(
            "expression style_cue must contain at least 2 normalized characters".to_string(),
        ));
    }
    if edited_fields || matches!(next_status, "ACTIVE" | "PINNED") {
        if !is_safe_expression_text(&row.situation, forbidden_terms, &blocked_names) {
            return Err(MemoryError::PolicyViolation(
                "expression situation failed PII/name/policy filter".to_string(),
            ));
        }
        if !is_safe_expression_text(&row.style_cue, forbidden_terms, &blocked_names) {
            return Err(MemoryError::PolicyViolation(
                "expression style_cue failed PII/name/policy filter".to_string(),
            ));
        }
    }
    // Check `(scope, style_norm)` uniqueness before UPDATE so edits never hit raw SQLite UNIQUE errors.
    let dup_exists: Option<i64> = conn
        .query_row(
            "SELECT expr_id FROM scope_expressions
             WHERE scope = ?1 AND style_norm = ?2 AND expr_id != ?3
             LIMIT 1",
            params![row.scope, row.style_norm, expr_id],
            |r| r.get(0),
        )
        .optional()?;
    if dup_exists.is_some() {
        return Err(MemoryError::PolicyViolation(
            "an expression cue with the same normalized phrasing already exists in this group"
                .to_string(),
        ));
    }
    row.status = next_status.to_string();
    row.updated_at = now_ts;
    conn.execute(
        "UPDATE scope_expressions
         SET situation = ?1, style_cue = ?2, style_norm = ?3, status = ?4, updated_at = ?5
         WHERE expr_id = ?6",
        params![
            row.situation,
            row.style_cue,
            row.style_norm,
            row.status,
            now_ts,
            expr_id
        ],
    )?;
    Ok(Some(row))
}
