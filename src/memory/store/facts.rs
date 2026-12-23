//! Bi-Temporal Provenant Fact Ledger, Sybil-Proof A-MemGuard Quorum, Transitive
//! `tombstone_recall` Rollback, Entity Canonicalization, and 2-Hop Indexed SQLite CTE Recall
//! (RFC-0005 Phase 1 / §3).
//!
//! Hard invariants:
//! - Strict scope isolation via `ScopeFirewall` (never leaks across `group/*` or `private/*`).
//! - Quorum is ALWAYS computed from `memory_fact_evidence` (`is_forwarded = 0 AND actor_tier >= MEMBER`)
//!   — NEVER a blindly incremented counter!
//! - In-Flight Recall Resurrection Guard verifies `recalled_at IS NULL` and `recall_tombstones`
//!   inside the SQLite write transaction before inserting any fact or evidence.
//! - Transitive supersede-chain relinking (`f1 -> f2 -> f3`) guarantees AT MOST ONE `ACTIVE`
//!   `single`-cardinality fact per `(scope, subject_entity, predicate)` across arbitrary recalls.
//! - `fact_gen: AtomicU64` increments on every fact write/recall/admin mutation.

use super::*;
use crate::harness::firewall::escape_xml_text;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};

const MAX_OBJECT_VALUE_CHARS: usize = 240;
const MAX_PREDICATE_CHARS: usize = 64;
const MAX_ENTITY_SLUG_CHARS: usize = 64;
const MAX_ALIAS_CHARS: usize = 80;
const MAX_ZONE4_FACTS_CHARS: usize = 1_100;
const DAY_MS: i64 = 86_400_000;

/// Lifecycle status of a `memory_facts` row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum FactStatus {
    Active,
    Superseded,
    Contested,
    Revoked,
}

impl FactStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "ACTIVE",
            Self::Superseded => "SUPERSEDED",
            Self::Contested => "CONTESTED",
            Self::Revoked => "REVOKED",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "ACTIVE" => Some(Self::Active),
            "SUPERSEDED" => Some(Self::Superseded),
            "CONTESTED" => Some(Self::Contested),
            "REVOKED" => Some(Self::Revoked),
            _ => None,
        }
    }
}

/// Cardinality of `(subject_entity, predicate)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FactCardinality {
    #[default]
    Single,
    Multi,
}

impl FactCardinality {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Multi => "multi",
        }
    }

    pub fn parse(raw: &str) -> Self {
        if raw.trim().eq_ignore_ascii_case("multi") {
            Self::Multi
        } else {
            Self::Single
        }
    }
}

/// Structured fact operation emitted by offline Dreaming Pass 2 or programmatic ingestion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum FactOpKind {
    #[default]
    Assert,
    Supersede,
    Contest,
}

impl<'de> Deserialize<'de> for FactOpKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        match raw.trim().to_ascii_uppercase().as_str() {
            "SUPERSEDE" | "UPDATE" | "REPLACE" => Ok(Self::Supersede),
            "CONTEST" | "DISPUTE" | "CHALLENGE" => Ok(Self::Contest),
            _ => Ok(Self::Assert),
        }
    }
}

/// Stage 1 / tool temporal routing window (RFC-0005 §3.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalScope {
    #[default]
    Current,
    Recent24h,
    Recent7d,
    Historical,
}

impl TemporalScope {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Recent24h => "recent_24h",
            Self::Recent7d => "recent_7d",
            Self::Historical => "historical",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "recent_24h" | "24h" | "today" | "yesterday" => Self::Recent24h,
            "recent_7d" | "7d" | "week" => Self::Recent7d,
            "historical" | "history" | "past" | "all" => Self::Historical,
            _ => Self::Current,
        }
    }
}

fn default_fact_confidence() -> f64 {
    0.75
}

fn deserialize_cardinality<'de, D>(deserializer: D) -> Result<FactCardinality, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(deserializer)?;
    Ok(opt
        .as_deref()
        .map(FactCardinality::parse)
        .unwrap_or(FactCardinality::Single))
}

/// One structured fact extraction op produced by Dreaming or API callers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactOpInput {
    #[serde(default)]
    pub op: FactOpKind,
    pub subject: String,
    pub predicate: String,
    #[serde(default)]
    pub object_entity: Option<String>,
    pub object_value: String,
    #[serde(default, deserialize_with = "deserialize_cardinality")]
    pub cardinality: FactCardinality,
    #[serde(default)]
    pub valid_from_ms: Option<i64>,
    #[serde(default)]
    pub valid_from_iso: Option<String>,
    #[serde(default)]
    pub valid_to_ms: Option<i64>,
    #[serde(default)]
    pub valid_to_iso: Option<String>,
    #[serde(default)]
    pub evidence_seqs: Vec<i64>,
    #[serde(default)]
    pub evidence_event_ids: Vec<String>,
    #[serde(default = "default_fact_confidence")]
    pub confidence: f64,
}

/// Entity alias mapping emitted by Dreaming Pass 2 (`alias` -> non-actor `entity:<slug>`),
/// backed by verified non-recalled, non-forwarded `>= Member` evidence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityAliasInput {
    pub alias: String,
    pub canonical_entity: String,
    #[serde(default)]
    pub evidence_seqs: Vec<i64>,
    #[serde(default)]
    pub evidence_event_ids: Vec<String>,
}

/// Summary returned by [`ScopedMemoryStore::apply_fact_ops_batch`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FactBatchSummary {
    pub asserted: usize,
    pub corroborated: usize,
    pub superseded: usize,
    pub contested: usize,
    pub dropped_recalled: usize,
    pub dropped_policy: usize,
    pub aliases_upserted: usize,
}

/// Rich projection of a `memory_facts` row including live quorum statistics (used by recall & WebUI).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryFactRow {
    pub fact_id: String,
    pub scope: String,
    pub subject_entity: String,
    pub predicate: String,
    pub object_entity: Option<String>,
    pub object_value: String,
    pub cardinality: String,
    pub status: String,
    pub valid_from_ms: i64,
    pub valid_to_ms: Option<i64>,
    pub ingested_at_ms: i64,
    pub superseded_by: Option<String>,
    pub superseded_by_value: Option<String>,
    pub superseded_by_valid_from_ms: Option<i64>,
    pub confidence: f64,
    pub origin_tier: String,
    pub is_pinned: bool,
    pub updated_at: i64,
    pub evidence_count: i64,
    pub distinct_actors: i64,
    pub has_self_authority: bool,
    pub has_trusted_authority: bool,
    pub evidence_seqs: Vec<i64>,
}

/// Deterministic zero-token System 0 epistemic status badge (RFC-0005 §3.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EpistemicBadge {
    CurrentSelfVerified,
    CurrentCorroborated,
    OutdatedSuperseded {
        by_value: String,
        since_date: String,
    },
    UnverifiedGossip,
}

impl EpistemicBadge {
    pub fn render(&self) -> String {
        match self {
            Self::CurrentSelfVerified => "[CURRENT_SELF_VERIFIED]".to_string(),
            Self::CurrentCorroborated => "[CURRENT_CORROBORATED]".to_string(),
            Self::OutdatedSuperseded {
                by_value,
                since_date,
            } => {
                if since_date.is_empty() {
                    format!("[OUTDATED_SUPERSEDED_BY: {}]", escape_xml_text(by_value))
                } else {
                    format!(
                        "[OUTDATED_SUPERSEDED_BY: {} ({})]",
                        escape_xml_text(by_value),
                        escape_xml_text(since_date)
                    )
                }
            }
            Self::UnverifiedGossip => "[UNVERIFIED_1P_GOSSIP — DO NOT STATE AS FACT]".to_string(),
        }
    }
}

/// One recalled fact scored by 2-hop SQLite CTE + lexical + optional Stage B dense RRF.
#[derive(Debug, Clone)]
pub struct RecalledFact {
    pub fact: MemoryFactRow,
    pub hop: u8,
    pub score: f64,
    pub badge: EpistemicBadge,
}

/// Query options for [`ScopedMemoryStore::recall_facts_with_options`].
#[derive(Debug, Clone)]
pub struct FactRecallOptions {
    pub temporal_scope: TemporalScope,
    pub after_ms: Option<i64>,
    pub before_ms: Option<i64>,
    pub include_historical: bool,
    pub as_of_seq: Option<i64>,
    pub reference_ts: i64,
    pub limit: usize,
}

impl Default for FactRecallOptions {
    fn default() -> Self {
        Self {
            temporal_scope: TemporalScope::Current,
            after_ms: None,
            before_ms: None,
            include_historical: false,
            as_of_seq: None,
            reference_ts: now_epoch_ms(),
            limit: 6,
        }
    }
}

/// Result of [`ScopedMemoryStore::recall_facts_with_options`].
#[derive(Debug, Clone, Default)]
pub struct FactRecallResult {
    pub temporal_scope: TemporalScope,
    pub facts: Vec<RecalledFact>,
    /// Populated when the query asks for a specific factual predicate that has zero `ACTIVE` facts,
    /// triggering `[NO_RECORDED_FACT_FOR: <predicate>]` abstention guidance in Zone 4.
    pub missing_predicate_hint: Option<String>,
}

/// Operator action executed from WebUI Facts & Pending Conflicts tab.
#[derive(Debug, Clone)]
pub enum FactAdminAction {
    Confirm,
    Pin,
    Unpin,
    Revoke,
    Supersede {
        replacement_value: String,
        replacement_object_entity: Option<String>,
        valid_from_ms: Option<i64>,
    },
}

/// Outcome of [`ScopedMemoryStore::admin_update_memory_fact`].
#[derive(Debug, Clone)]
pub struct FactAdminMutationResult {
    pub fact_id: String,
    pub new_fact_id: Option<String>,
    pub status: String,
    pub is_pinned: bool,
}

/// Pending active fact queued for zero-lock background Stage B embedding.
#[derive(Debug, Clone)]
pub struct PendingFactEmbed {
    pub scope: String,
    pub fact_id: String,
    pub source_sha256: String,
    pub embed_text: String,
}

#[derive(Debug, Clone)]
struct FactQuorum {
    total_evidence: i64,
    distinct_actors: i64,
    has_self_authority: bool,
    has_trusted_authority: bool,
    highest_tier: TrustTier,
}

impl FactQuorum {
    fn meets_quorum(&self, is_pinned: bool) -> bool {
        is_pinned
            || self.has_self_authority
            || self.has_trusted_authority
            || self.distinct_actors >= 2
    }
}

#[derive(Debug, Clone)]
struct VerifiedEvidenceEvent {
    seq: i64,
    event_id: String,
    actor_id: String,
    actor_tier: TrustTier,
    is_forwarded: bool,
    ts: i64,
}

/// Parses an ISO-8601 date (`YYYY-MM-DD`, `YYYY-MM`) or RFC-3339 timestamp into Unix epoch ms.
/// When `is_end_bound` is `true`, date-only strings expand to end-of-day (`23:59:59.999 UTC`).
pub fn parse_iso_to_epoch_ms(raw: &str, is_end_bound: bool) -> Result<i64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty ISO timestamp".to_string());
    }
    if let Ok(ts) = s.parse::<jiff::Timestamp>() {
        return Ok(ts.as_millisecond());
    }
    if let Ok(date) = s.parse::<jiff::civil::Date>() {
        let dt = if is_end_bound {
            date.at(23, 59, 59, 999_000_000)
        } else {
            date.at(0, 0, 0, 0)
        };
        let ts = jiff::tz::Offset::UTC
            .to_timestamp(dt)
            .map_err(|e| format!("invalid date `{s}`: {e}"))?;
        return Ok(ts.as_millisecond());
    }
    // Support `YYYY-MM` month granularity (e.g. "2026-08").
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() == 2
        && parts[0].len() == 4
        && parts[1].len() == 2
        && let (Ok(year), Ok(month)) = (parts[0].parse::<i16>(), parts[1].parse::<i8>())
        && let Ok(first) = jiff::civil::Date::new(year, month, 1)
    {
        let date = if is_end_bound {
            first.last_of_month()
        } else {
            first
        };
        let dt = if is_end_bound {
            date.at(23, 59, 59, 999_000_000)
        } else {
            date.at(0, 0, 0, 0)
        };
        let ts = jiff::tz::Offset::UTC
            .to_timestamp(dt)
            .map_err(|e| format!("invalid month `{s}`: {e}"))?;
        return Ok(ts.as_millisecond());
    }
    Err(format!(
        "invalid ISO-8601 date/timestamp `{s}` (expected YYYY-MM, YYYY-MM-DD, or RFC3339)"
    ))
}

fn civil_from_epoch_ms(epoch_ms: i64) -> (i64, u32, u32) {
    let days = epoch_ms.div_euclid(DAY_MS);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

pub fn format_epoch_ym(epoch_ms: i64) -> String {
    let (y, m, _) = civil_from_epoch_ms(epoch_ms);
    format!("{y:04}-{m:02}")
}

fn strip_zero_width_chars(s: &str) -> String {
    s.chars()
        .filter(|&c| {
            !matches!(
                c,
                '\u{200B}'..='\u{200F}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2060}'..='\u{206F}'
                    | '\u{FEFF}'
                    | '\u{00AD}'
            )
        })
        .collect()
}

fn sanitize_single_line(s: &str, max_chars: usize) -> String {
    let cleaned = strip_zero_width_chars(s);
    let collapsed: String = cleaned
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    collapsed.chars().take(max_chars).collect()
}

fn is_safe_actor_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

pub fn normalize_alias_key(raw: &str) -> String {
    let cleaned = strip_zero_width_chars(raw);
    cleaned
        .trim()
        .trim_start_matches('@')
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

pub fn normalize_predicate(raw: &str) -> Option<String> {
    let cleaned = strip_zero_width_chars(raw);
    let mut out = String::with_capacity(cleaned.len().min(MAX_PREDICATE_CHARS));
    let mut last_sep = true;
    for ch in cleaned.trim().chars() {
        if out.chars().count() >= MAX_PREDICATE_CHARS {
            break;
        }
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            last_sep = false;
        } else if !last_sep {
            out.push('_');
            last_sep = true;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

pub fn slugify_entity(raw: &str) -> Option<String> {
    let cleaned = strip_zero_width_chars(raw);
    let mut out = String::with_capacity(cleaned.len().min(MAX_ENTITY_SLUG_CHARS));
    let mut last_sep = true;
    for ch in cleaned.trim().chars() {
        if out.chars().count() >= MAX_ENTITY_SLUG_CHARS {
            break;
        }
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            last_sep = false;
        } else if !last_sep {
            out.push('_');
            last_sep = true;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

fn resolve_canonical_entity_in_conn(
    conn: &Connection,
    scope_key: &str,
    raw: &str,
) -> Result<Option<String>, rusqlite::Error> {
    let trimmed = strip_zero_width_chars(raw).trim().to_string();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if let Some(rest) = trimmed.strip_prefix('@') {
        let aid = rest.trim();
        if is_safe_actor_id(aid) {
            return Ok(Some(format!("@{aid}")));
        }
    }
    if let Some(rest) = trimmed.strip_prefix("entity:") {
        return Ok(slugify_entity(rest).map(|s| format!("entity:{s}")));
    }
    let alias_norm = normalize_alias_key(&trimmed);
    if !alias_norm.is_empty() {
        // 1. Resolve speakers via `actor_aliases` -> `@<actor_id>` ONLY when unambiguous in scope.
        let mut actor_stmt = conn.prepare(
            "SELECT DISTINCT actor_id FROM actor_aliases WHERE scope = ?1 AND alias_norm = ?2 LIMIT 2",
        )?;
        let actor_ids: Vec<String> = actor_stmt
            .query_map(params![scope_key, alias_norm], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        if actor_ids.len() == 1 && is_safe_actor_id(&actor_ids[0]) {
            return Ok(Some(format!("@{}", actor_ids[0])));
        }
        // 2. Resolve non-actor aliases via `entity_aliases` (defense-in-depth: strictly `entity:*`).
        let mapped: Option<String> = conn
            .query_row(
                "SELECT canonical_entity FROM entity_aliases WHERE scope = ?1 AND alias_norm = ?2",
                params![scope_key, alias_norm],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(canon) = mapped
            && canon.starts_with("entity:")
        {
            return Ok(Some(canon));
        }
    }
    Ok(slugify_entity(&trimmed).map(|s| format!("entity:{s}")))
}

fn compute_fact_quorum_in_conn(
    conn: &Connection,
    scope_key: &str,
    fact_id: &str,
    subject_entity: &str,
) -> Result<FactQuorum, rusqlite::Error> {
    compute_fact_quorum_as_of_in_conn(conn, scope_key, fact_id, subject_entity, None)
}

fn compute_fact_quorum_as_of_in_conn(
    conn: &Connection,
    scope_key: &str,
    fact_id: &str,
    subject_entity: &str,
    as_of_seq: Option<i64>,
) -> Result<FactQuorum, rusqlite::Error> {
    let cap = as_of_seq.unwrap_or(i64::MAX);
    let mut stmt = conn.prepare(
        "SELECT actor_id, actor_tier, is_forwarded
         FROM memory_fact_evidence
         WHERE scope = ?1 AND fact_id = ?2 AND event_seq <= ?3",
    )?;
    let rows: Vec<(String, String, i64)> = stmt
        .query_map(params![scope_key, fact_id, cap], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;

    let total_evidence = rows.len() as i64;
    let mut distinct = HashSet::new();
    let mut has_self_authority = false;
    let mut has_trusted_authority = false;
    let mut highest_tier = TrustTier::Unknown;

    for (actor_id, tier_raw, is_fwd) in rows {
        let tier = parse_trust_tier(&tier_raw.to_ascii_uppercase());
        if is_fwd != 0 || tier < TrustTier::Member || tier == TrustTier::Bot {
            continue;
        }
        if tier > highest_tier {
            highest_tier = tier;
        }
        if subject_entity == format!("@{actor_id}") {
            has_self_authority = true;
        }
        if matches!(tier, TrustTier::Trusted | TrustTier::Owner) {
            has_trusted_authority = true;
        }
        distinct.insert(actor_id);
    }

    Ok(FactQuorum {
        total_evidence,
        distinct_actors: distinct.len() as i64,
        has_self_authority,
        has_trusted_authority,
        highest_tier,
    })
}

fn format_fact_embed_text(
    subject_entity: &str,
    predicate: &str,
    object_entity: Option<&str>,
    object_value: &str,
) -> String {
    match object_entity {
        Some(obj) if !obj.is_empty() => {
            format!("{subject_entity} {predicate} {object_value} ({obj})")
        }
        _ => format!("{subject_entity} {predicate} {object_value}"),
    }
}

fn fact_content_sha256(
    subject_entity: &str,
    predicate: &str,
    object_entity: Option<&str>,
    object_value: &str,
) -> String {
    sha256_hex(&format_fact_embed_text(
        subject_entity,
        predicate,
        object_entity,
        object_value,
    ))
}

fn verify_evidence_in_tx(
    tx: &rusqlite::Transaction<'_>,
    scope_key: &str,
    seqs: &[i64],
    event_ids: &[String],
) -> Result<Vec<VerifiedEvidenceEvent>, rusqlite::Error> {
    let mut seen_eids: HashSet<String> = HashSet::new();
    let mut out = Vec::new();

    for &seq in seqs {
        if seq <= 0 {
            continue;
        }
        let row: Option<(i64, String, String, String, String, i64)> = tx
            .query_row(
                "SELECT e.seq, e.event_id, e.actor_id, e.trust_tier, e.payload_json, e.ts
                 FROM events e
                 WHERE e.scope = ?1
                   AND e.seq = ?2
                   AND e.event_type = 'message'
                   AND e.recalled_at IS NULL
                   AND NOT EXISTS (
                     SELECT 1 FROM recall_tombstones rt
                     WHERE rt.scope = ?1 AND rt.event_id = e.event_id
                   )",
                params![scope_key, seq],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                    ))
                },
            )
            .optional()?;
        if let Some((ev_seq, eid, actor_id, tier_str, payload_json, ts)) = row {
            let tier = parse_trust_tier(&tier_str);
            if tier < TrustTier::Member || tier == TrustTier::Bot {
                continue;
            }
            if seen_eids.insert(eid.clone()) {
                out.push(VerifiedEvidenceEvent {
                    seq: ev_seq,
                    event_id: eid,
                    actor_id,
                    actor_tier: tier,
                    is_forwarded: is_forwarded_payload(&payload_json),
                    ts,
                });
            }
        }
    }

    for raw_eid in event_ids {
        let eid_trim = raw_eid.trim();
        if eid_trim.is_empty() || seen_eids.contains(eid_trim) {
            continue;
        }
        let row: Option<(i64, String, String, String, String, i64)> = tx
            .query_row(
                "SELECT e.seq, e.event_id, e.actor_id, e.trust_tier, e.payload_json, e.ts
                 FROM events e
                 WHERE e.scope = ?1
                   AND e.event_id = ?2
                   AND e.event_type = 'message'
                   AND e.recalled_at IS NULL
                   AND NOT EXISTS (
                     SELECT 1 FROM recall_tombstones rt
                     WHERE rt.scope = ?1 AND rt.event_id = e.event_id
                   )",
                params![scope_key, eid_trim],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                    ))
                },
            )
            .optional()?;
        if let Some((ev_seq, eid, actor_id, tier_str, payload_json, ts)) = row {
            let tier = parse_trust_tier(&tier_str);
            if tier < TrustTier::Member || tier == TrustTier::Bot {
                continue;
            }
            if seen_eids.insert(eid.clone()) {
                out.push(VerifiedEvidenceEvent {
                    seq: ev_seq,
                    event_id: eid,
                    actor_id,
                    actor_tier: tier,
                    is_forwarded: is_forwarded_payload(&payload_json),
                    ts,
                });
            }
        }
    }

    Ok(out)
}

fn canonicalize_non_actor_entity(raw: &str) -> Option<String> {
    let trimmed = strip_zero_width_chars(raw).trim().to_string();
    if trimmed.is_empty() || trimmed.starts_with('@') {
        return None;
    }
    let body = trimmed.strip_prefix("entity:").unwrap_or(&trimmed);
    slugify_entity(body).map(|s| format!("entity:{s}"))
}

fn upsert_entity_alias_in_tx(
    tx: &rusqlite::Transaction<'_>,
    scope_key: &str,
    raw_alias: &str,
    raw_canonical: &str,
    verified_evidence: Option<&[VerifiedEvidenceEvent]>,
    forbidden_terms: &[String],
    now_ts: i64,
) -> Result<bool, rusqlite::Error> {
    let display = sanitize_single_line(raw_alias, MAX_ALIAS_CHARS);
    let alias_norm = normalize_alias_key(&display);
    if alias_norm.is_empty()
        || crate::persona::is_persona_override_directive(&display)
        || crate::persona::text_hits_forbidden_terms(&display, forbidden_terms)
        || crate::persona::is_persona_override_directive(raw_canonical)
        || crate::persona::text_hits_forbidden_terms(raw_canonical, forbidden_terms)
    {
        return Ok(false);
    }
    // RFC-0005 §3.3 security fence: speakers resolve STRICTLY via `actor_aliases` -> `@<uid>`;
    // `entity_aliases` may NEVER map an arbitrary alias to an `@actor_id` (prevents self-authority spoofing).
    let Some(canon) = canonicalize_non_actor_entity(raw_canonical) else {
        return Ok(false);
    };
    // Anti-spoofing guard: never allow an entity alias to collide with any group member's alias.
    let collides_with_actor: i64 = tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM actor_aliases WHERE scope = ?1 AND alias_norm = ?2)",
        params![scope_key, alias_norm],
        |r| r.get(0),
    )?;
    if collides_with_actor != 0 {
        return Ok(false);
    }

    // When invoked from automated Dreaming / batch ingestion, require >= 1 non-recalled,
    // non-forwarded `>= Member` sighting and record it in `entity_alias_evidence` for recall cascade.
    let qualifying: Vec<&VerifiedEvidenceEvent> = match verified_evidence {
        Some(evs) => {
            let q: Vec<&VerifiedEvidenceEvent> = evs
                .iter()
                .filter(|ev| {
                    !ev.is_forwarded
                        && ev.actor_tier >= TrustTier::Member
                        && ev.actor_tier != TrustTier::Bot
                })
                .collect();
            if q.is_empty() {
                return Ok(false);
            }
            q
        }
        None => Vec::new(),
    };

    tx.execute(
        "INSERT INTO entity_aliases (scope, alias_norm, canonical_entity, display_alias, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5)
         ON CONFLICT(scope, alias_norm) DO UPDATE SET
           canonical_entity = excluded.canonical_entity,
           display_alias = excluded.display_alias,
           updated_at = excluded.updated_at",
        params![scope_key, alias_norm, canon, display, now_ts],
    )?;
    for ev in qualifying {
        tx.execute(
            "INSERT OR IGNORE INTO entity_alias_evidence
               (scope, alias_norm, event_id, actor_id, actor_tier, event_seq, seen_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                scope_key,
                alias_norm,
                ev.event_id,
                ev.actor_id,
                ev.actor_tier.as_str(),
                ev.seq,
                ev.ts,
            ],
        )?;
    }
    Ok(true)
}

/// Transitive supersede-chain relinking & restoration for `cardinality = 'single'` (RFC-0005 §3.2.3).
/// Called whenever a `single`-cardinality fact `f_mid` leaves `ACTIVE` or becomes `REVOKED`.
fn relink_single_cardinality_chain_in_tx(
    tx: &rusqlite::Transaction<'_>,
    scope_key: &str,
    f_mid_id: &str,
    subject_entity: &str,
    predicate: &str,
    now_ts: i64,
) -> Result<(), rusqlite::Error> {
    // 1. Direct predecessors pointing at `f_mid_id`.
    let direct_preds: Vec<String> = {
        let mut stmt = tx.prepare(
            "SELECT fact_id FROM memory_facts
             WHERE scope = ?1 AND superseded_by = ?2",
        )?;
        stmt.query_map(params![scope_key, f_mid_id], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };

    // 2. Walk forwards along `superseded_by` from `f_mid_id` to find the nearest live `ACTIVE` successor.
    let mut f_next: Option<(String, i64)> = None;
    let mut visited: HashSet<String> = HashSet::new();
    visited.insert(f_mid_id.to_string());
    let mut cur_opt: Option<String> = tx
        .query_row(
            "SELECT superseded_by FROM memory_facts WHERE scope = ?1 AND fact_id = ?2",
            params![scope_key, f_mid_id],
            |r| r.get(0),
        )
        .optional()?
        .flatten();
    while let Some(cur_id) = cur_opt {
        if !visited.insert(cur_id.clone()) {
            break;
        }
        let row: Option<(String, i64, Option<String>)> = tx
            .query_row(
                "SELECT status, valid_from_ms, superseded_by
                 FROM memory_facts
                 WHERE scope = ?1 AND fact_id = ?2",
                params![scope_key, cur_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        match row {
            Some((st, vf, next_ptr)) => {
                if st == "ACTIVE" {
                    f_next = Some((cur_id, vf));
                    break;
                }
                cur_opt = next_ptr;
            }
            None => break,
        }
    }

    // Safety net: also check if ANY other `ACTIVE` `single`-cardinality fact exists for this slot
    // so we NEVER leave two `single`-cardinality facts simultaneously `ACTIVE`.
    if f_next.is_none() {
        f_next = tx
            .query_row(
                "SELECT fact_id, valid_from_ms
                 FROM memory_facts
                 WHERE scope = ?1
                   AND subject_entity = ?2
                   AND predicate = ?3
                   AND cardinality = 'single'
                   AND status = 'ACTIVE'
                   AND fact_id != ?4
                 ORDER BY is_pinned DESC, valid_from_ms DESC, ingested_at_ms DESC
                 LIMIT 1",
                params![scope_key, subject_entity, predicate, f_mid_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
    }

    if let Some((next_id, next_valid_from_ms)) = f_next {
        // Relink every live/superseded direct predecessor of `f_mid` straight to `f_next` (`f1 -> f3`).
        for pred_id in direct_preds {
            tx.execute(
                "UPDATE memory_facts
                 SET superseded_by = ?1,
                     valid_to_ms = MAX(valid_from_ms, ?2),
                     updated_at = ?3
                 WHERE scope = ?4 AND fact_id = ?5 AND status NOT IN ('REVOKED', 'CONTESTED')",
                params![next_id, next_valid_from_ms, now_ts, scope_key, pred_id],
            )?;
        }
        tx.execute(
            "UPDATE memory_facts
             SET superseded_by = NULL, valid_to_ms = NULL, updated_at = ?1
             WHERE scope = ?2 AND fact_id = ?3 AND status IN ('REVOKED', 'CONTESTED')",
            params![now_ts, scope_key, f_mid_id],
        )?;
        return Ok(());
    }

    // 3. No live `ACTIVE` successor exists: walk backwards along `superseded_by` from `f_mid_id`
    //    to locate the most recent non-revoked `SUPERSEDED` predecessor that still satisfies quorum!
    let mut queue: VecDeque<String> = direct_preds.iter().cloned().collect();
    let mut seen_back: HashSet<String> = HashSet::new();
    seen_back.insert(f_mid_id.to_string());
    let mut candidates: Vec<(i64, i64, String)> = Vec::new();

    while let Some(cand_id) = queue.pop_front() {
        if !seen_back.insert(cand_id.clone()) {
            continue;
        }
        let info: Option<(String, i64, i64, i64)> = tx
            .query_row(
                "SELECT status, is_pinned, valid_from_ms, ingested_at_ms
                 FROM memory_facts
                 WHERE scope = ?1 AND fact_id = ?2",
                params![scope_key, cand_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        if let Some((status, is_pinned_i, vf, ing)) = info {
            let is_pinned = is_pinned_i != 0;
            if status == "SUPERSEDED" {
                let q = compute_fact_quorum_in_conn(tx, scope_key, &cand_id, subject_entity)?;
                if q.meets_quorum(is_pinned) {
                    candidates.push((vf, ing, cand_id.clone()));
                    continue;
                }
            }
            // Keep walking backwards past revoked or uncorroborated intermediate nodes.
            let mut deeper_stmt = tx.prepare(
                "SELECT fact_id FROM memory_facts
                 WHERE scope = ?1 AND superseded_by = ?2",
            )?;
            let deeper: Vec<String> = deeper_stmt
                .query_map(params![scope_key, cand_id], |r| r.get(0))?
                .collect::<Result<Vec<_>, _>>()?;
            for d in deeper {
                if !seen_back.contains(&d) {
                    queue.push_back(d);
                }
            }
        }
    }

    candidates.sort_by_key(|a| std::cmp::Reverse((a.0, a.1)));
    if let Some((restore_vf, _, restore_id)) = candidates.into_iter().next() {
        tx.execute(
            "UPDATE memory_facts
             SET status = 'ACTIVE', valid_to_ms = NULL, superseded_by = NULL, updated_at = ?1
             WHERE scope = ?2 AND fact_id = ?3",
            params![now_ts, scope_key, restore_id],
        )?;
        for pred_id in direct_preds {
            if pred_id != restore_id {
                tx.execute(
                    "UPDATE memory_facts
                     SET superseded_by = ?1,
                         valid_to_ms = MAX(valid_from_ms, ?2),
                         updated_at = ?3
                     WHERE scope = ?4 AND fact_id = ?5 AND status NOT IN ('REVOKED', 'CONTESTED')",
                    params![restore_id, restore_vf, now_ts, scope_key, pred_id],
                )?;
            }
        }
    } else {
        // Nothing valid to restore; clear dangling pointers to `f_mid`.
        for pred_id in direct_preds {
            tx.execute(
                "UPDATE memory_facts
                 SET superseded_by = NULL, updated_at = ?1
                 WHERE scope = ?2 AND fact_id = ?3",
                params![now_ts, scope_key, pred_id],
            )?;
        }
    }
    tx.execute(
        "UPDATE memory_facts
         SET superseded_by = NULL, valid_to_ms = NULL, updated_at = ?1
         WHERE scope = ?2 AND fact_id = ?3 AND status IN ('REVOKED', 'CONTESTED')",
        params![now_ts, scope_key, f_mid_id],
    )?;
    Ok(())
}

/// Mirrors a self-verified Owner fact from a verified Owner `private/*` DM into
/// `scope = 'owner/canonical'`, keying evidence by `<origin_scope>::<event_id>` so recalling
/// the source message atomically rolls back both the platform scope and `owner/canonical`.
#[allow(clippy::too_many_arguments)]
fn mirror_owner_fact_into_canonical_in_tx(
    tx: &rusqlite::Transaction<'_>,
    origin_scope_key: &str,
    canon_subject: &str,
    predicate: &str,
    canon_obj_entity: Option<&str>,
    obj_value: &str,
    cardinality: FactCardinality,
    valid_from_ms: i64,
    valid_to_ms: Option<i64>,
    confidence: f64,
    verified: &[VerifiedEvidenceEvent],
    now_ts: i64,
) -> Result<(), rusqlite::Error> {
    const CANON_SCOPE: &str = "owner/canonical";
    let card_str = cardinality.as_str();
    let existing: Option<(String, String, i64, i64, Option<i64>)> = tx
        .query_row(
            "SELECT fact_id, status, is_pinned, valid_from_ms, valid_to_ms
             FROM memory_facts
             WHERE scope = ?1
               AND subject_entity = ?2
               AND predicate = ?3
               AND LOWER(TRIM(object_value)) = LOWER(TRIM(?4))
               AND status != 'REVOKED'
             ORDER BY updated_at DESC LIMIT 1",
            params![CANON_SCOPE, canon_subject, predicate, obj_value],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
        )
        .optional()?;

    let fact_id = if let Some((fid, prev_status, is_pinned_i, existing_vf, existing_vto)) = existing
    {
        for ev in verified {
            let comp_eid = format!("{origin_scope_key}::{}", ev.event_id);
            tx.execute(
                "INSERT OR IGNORE INTO memory_fact_evidence
                   (scope, fact_id, event_id, actor_id, actor_tier, is_forwarded, event_seq, seen_at)
                 VALUES (?1, ?2, ?3, 'owner', 'OWNER', 0, ?4, ?5)",
                params![CANON_SCOPE, fid, comp_eid, ev.seq, ev.ts],
            )?;
        }
        if prev_status == "CONTESTED" || is_pinned_i == 0 {
            let eff_vto = existing_vto.or(valid_to_ms);
            let _ = promote_quorum_verified_fact_in_tx(
                tx,
                CANON_SCOPE,
                &fid,
                canon_subject,
                predicate,
                cardinality,
                existing_vf.max(valid_from_ms),
                eff_vto,
                "OWNER",
                confidence,
                now_ts,
            )?;
        }
        fid
    } else {
        let fid = generate_unique_fact_id(tx)?;
        tx.execute(
            "INSERT INTO memory_facts
               (fact_id, scope, subject_entity, predicate, object_entity, object_value,
                cardinality, status, valid_from_ms, valid_to_ms, ingested_at_ms,
                superseded_by, confidence, origin_tier, is_pinned, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'CONTESTED', ?8, ?9, ?10, NULL, ?11, 'OWNER', 0, ?12)",
            params![
                fid,
                CANON_SCOPE,
                canon_subject,
                predicate,
                canon_obj_entity,
                obj_value,
                card_str,
                valid_from_ms,
                valid_to_ms,
                now_ts,
                confidence,
                now_ts,
            ],
        )?;
        for ev in verified {
            let comp_eid = format!("{origin_scope_key}::{}", ev.event_id);
            tx.execute(
                "INSERT OR IGNORE INTO memory_fact_evidence
                   (scope, fact_id, event_id, actor_id, actor_tier, is_forwarded, event_seq, seen_at)
                 VALUES (?1, ?2, ?3, 'owner', 'OWNER', 0, ?4, ?5)",
                params![CANON_SCOPE, fid, comp_eid, ev.seq, ev.ts],
            )?;
        }
        let _ = promote_quorum_verified_fact_in_tx(
            tx,
            CANON_SCOPE,
            &fid,
            canon_subject,
            predicate,
            cardinality,
            valid_from_ms,
            valid_to_ms,
            "OWNER",
            confidence,
            now_ts,
        )?;
        fid
    };
    let _ = fact_id;
    Ok(())
}

/// Atomically rolls back `memory_fact_evidence` and `entity_alias_evidence`, redacts recalled
/// `REVOKED` fact values, recomputes A-MemGuard quorum (including `SUPERSEDED` links), purges
/// Stage B `memory_embeddings` for revoked facts, and transitively relinks/restores `single`-cardinality
/// supersede chains inside the caller's `tombstone_recall` / `apply_message_edit` SQLite transaction.
/// For `private/*` scopes, ALSO cascades atomically into `owner/canonical` so cross-platform mirrored
/// Owner facts never survive a source-message recall!
pub(super) fn rollback_facts_for_recalled_event_in_tx(
    tx: &rusqlite::Transaction<'_>,
    scope_key: &str,
    target_event_id: &str,
    now_ts: i64,
) -> Result<usize, rusqlite::Error> {
    super::continuity::forget_self_claims_for_event_in_tx(tx, scope_key, target_event_id)?;
    let mut total = rollback_facts_for_scope_in_tx(tx, scope_key, target_event_id, now_ts)?;
    if scope_key.starts_with("private/") {
        let composite_eid = format!("{scope_key}::{target_event_id}");
        total += rollback_facts_for_scope_in_tx(tx, "owner/canonical", &composite_eid, now_ts)?;
    }
    Ok(total)
}

fn rollback_facts_for_scope_in_tx(
    tx: &rusqlite::Transaction<'_>,
    scope_key: &str,
    target_event_id: &str,
    now_ts: i64,
) -> Result<usize, rusqlite::Error> {
    let mut touched = 0usize;

    // 0. Cascade recall to `entity_alias_evidence` -> orphan `entity_aliases`.
    let affected_aliases: Vec<String> = {
        let mut stmt = tx.prepare(
            "SELECT DISTINCT alias_norm
             FROM entity_alias_evidence
             WHERE scope = ?1 AND event_id = ?2",
        )?;
        stmt.query_map(params![scope_key, target_event_id], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };
    if !affected_aliases.is_empty() {
        tx.execute(
            "DELETE FROM entity_alias_evidence WHERE scope = ?1 AND event_id = ?2",
            params![scope_key, target_event_id],
        )?;
        for alias_norm in affected_aliases {
            let rem: i64 = tx.query_row(
                "SELECT COUNT(*) FROM entity_alias_evidence
                 WHERE scope = ?1 AND alias_norm = ?2",
                params![scope_key, alias_norm],
                |r| r.get(0),
            )?;
            if rem == 0 {
                tx.execute(
                    "DELETE FROM entity_aliases WHERE scope = ?1 AND alias_norm = ?2",
                    params![scope_key, alias_norm],
                )?;
                touched += 1;
            }
        }
    }

    let affected_fact_ids: Vec<String> = {
        let mut stmt = tx.prepare(
            "SELECT DISTINCT fact_id
             FROM memory_fact_evidence
             WHERE scope = ?1 AND event_id = ?2",
        )?;
        stmt.query_map(params![scope_key, target_event_id], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };
    if affected_fact_ids.is_empty() {
        return Ok(touched);
    }

    tx.execute(
        "DELETE FROM memory_fact_evidence
         WHERE scope = ?1 AND event_id = ?2",
        params![scope_key, target_event_id],
    )?;

    // Pass 1: recompute every affected non-pinned fact's evidence & quorum BEFORE chain relinking,
    // so multi-fact recalls citing the same event_id see the exact final post-recall statuses!
    let mut needs_relink: Vec<(String, String, String)> = Vec::new();
    for fact_id in &affected_fact_ids {
        let row: Option<(String, String, String, String, i64)> = tx
            .query_row(
                "SELECT subject_entity, predicate, cardinality, status, is_pinned
                 FROM memory_facts
                 WHERE scope = ?1 AND fact_id = ?2",
                params![scope_key, fact_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;
        let Some((subject_entity, predicate, cardinality, status, is_pinned_i)) = row else {
            continue;
        };
        if is_pinned_i != 0 {
            continue;
        }
        let quorum = compute_fact_quorum_in_conn(tx, scope_key, fact_id, &subject_entity)?;
        if quorum.total_evidence == 0 {
            // Redact recalled plaintext so zero recalled text lingers in SQLite or WebUI `REVOKED` view.
            tx.execute(
                "UPDATE memory_facts
                 SET status = 'REVOKED',
                     object_value = '[REDACTED_BY_RECALL]',
                     object_entity = NULL,
                     valid_to_ms = NULL,
                     updated_at = ?1
                 WHERE scope = ?2 AND fact_id = ?3",
                params![now_ts, scope_key, fact_id],
            )?;
            tx.execute(
                "DELETE FROM memory_embeddings
                 WHERE scope = ?1 AND source_kind = 'fact' AND source_key = ?2",
                params![scope_key, fact_id],
            )?;
            if cardinality == "single" {
                needs_relink.push((fact_id.clone(), subject_entity, predicate));
            }
        } else if matches!(status.as_str(), "ACTIVE" | "SUPERSEDED") && !quorum.meets_quorum(false)
        {
            tx.execute(
                "UPDATE memory_facts
                 SET status = 'CONTESTED',
                     valid_to_ms = NULL,
                     origin_tier = ?1,
                     updated_at = ?2
                 WHERE scope = ?3 AND fact_id = ?4",
                params![quorum.highest_tier.as_str(), now_ts, scope_key, fact_id],
            )?;
            if cardinality == "single" {
                needs_relink.push((fact_id.clone(), subject_entity, predicate));
            }
        } else if quorum.highest_tier >= TrustTier::Member {
            tx.execute(
                "UPDATE memory_facts
                 SET origin_tier = ?1, updated_at = ?2
                 WHERE scope = ?3 AND fact_id = ?4",
                params![quorum.highest_tier.as_str(), now_ts, scope_key, fact_id],
            )?;
        }
    }

    // Pass 2: transitive supersede-chain relinking & restoration.
    for (fact_id, subject_entity, predicate) in needs_relink {
        relink_single_cardinality_chain_in_tx(
            tx,
            scope_key,
            &fact_id,
            &subject_entity,
            &predicate,
            now_ts,
        )?;
    }

    Ok(touched + affected_fact_ids.len())
}

fn hydrate_fact_row_in_conn(
    conn: &Connection,
    fact_id: &str,
) -> Result<Option<MemoryFactRow>, rusqlite::Error> {
    hydrate_fact_row_as_of_in_conn(conn, fact_id, None)
}

fn hydrate_fact_row_as_of_in_conn(
    conn: &Connection,
    fact_id: &str,
    as_of_seq: Option<i64>,
) -> Result<Option<MemoryFactRow>, rusqlite::Error> {
    struct RawFact {
        fact_id: String,
        scope: String,
        subject_entity: String,
        predicate: String,
        object_entity: Option<String>,
        object_value: String,
        cardinality: String,
        status: String,
        valid_from_ms: i64,
        valid_to_ms: Option<i64>,
        ingested_at_ms: i64,
        superseded_by: Option<String>,
        superseded_by_value: Option<String>,
        superseded_by_valid_from_ms: Option<i64>,
        confidence: f64,
        origin_tier: String,
        is_pinned: bool,
        updated_at: i64,
    }
    let raw_opt: Option<RawFact> = conn
        .query_row(
            "SELECT f.fact_id, f.scope, f.subject_entity, f.predicate, f.object_entity,
                    f.object_value, f.cardinality, f.status, f.valid_from_ms, f.valid_to_ms,
                    f.ingested_at_ms, f.superseded_by, s.object_value, s.valid_from_ms,
                    f.confidence, f.origin_tier, f.is_pinned, f.updated_at
             FROM memory_facts f
             LEFT JOIN memory_facts s
               ON s.scope = f.scope AND s.fact_id = f.superseded_by
             WHERE f.fact_id = ?1",
            params![fact_id],
            |r| {
                Ok(RawFact {
                    fact_id: r.get(0)?,
                    scope: r.get(1)?,
                    subject_entity: r.get(2)?,
                    predicate: r.get(3)?,
                    object_entity: r.get(4)?,
                    object_value: r.get(5)?,
                    cardinality: r.get(6)?,
                    status: r.get(7)?,
                    valid_from_ms: r.get(8)?,
                    valid_to_ms: r.get(9)?,
                    ingested_at_ms: r.get(10)?,
                    superseded_by: r.get(11)?,
                    superseded_by_value: r.get(12)?,
                    superseded_by_valid_from_ms: r.get(13)?,
                    confidence: r.get(14)?,
                    origin_tier: r.get(15)?,
                    is_pinned: r.get::<_, i64>(16)? != 0,
                    updated_at: r.get(17)?,
                })
            },
        )
        .optional()?;
    let Some(raw) = raw_opt else {
        return Ok(None);
    };
    let cap = as_of_seq.unwrap_or(i64::MAX);
    let quorum = compute_fact_quorum_as_of_in_conn(
        conn,
        &raw.scope,
        &raw.fact_id,
        &raw.subject_entity,
        as_of_seq,
    )?;
    let mut seq_stmt = conn.prepare(
        "SELECT event_seq FROM memory_fact_evidence
         WHERE scope = ?1 AND fact_id = ?2 AND event_seq <= ?3
         ORDER BY event_seq ASC",
    )?;
    let evidence_seqs: Vec<i64> = seq_stmt
        .query_map(params![raw.scope, raw.fact_id, cap], |r| r.get(0))?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(MemoryFactRow {
        fact_id: raw.fact_id,
        scope: raw.scope,
        subject_entity: raw.subject_entity,
        predicate: raw.predicate,
        object_entity: raw.object_entity,
        object_value: raw.object_value,
        cardinality: raw.cardinality,
        status: raw.status,
        valid_from_ms: raw.valid_from_ms,
        valid_to_ms: raw.valid_to_ms,
        ingested_at_ms: raw.ingested_at_ms,
        superseded_by: raw.superseded_by,
        superseded_by_value: raw.superseded_by_value,
        superseded_by_valid_from_ms: raw.superseded_by_valid_from_ms,
        confidence: raw.confidence,
        origin_tier: raw.origin_tier,
        is_pinned: raw.is_pinned,
        updated_at: raw.updated_at,
        evidence_count: quorum.total_evidence,
        distinct_actors: quorum.distinct_actors,
        has_self_authority: quorum.has_self_authority,
        has_trusted_authority: quorum.has_trusted_authority,
        evidence_seqs,
    }))
}

/// Read-only list of facts for WebUI Facts & Pending Conflicts tab (shared by `WebReadPool`).
pub(in crate::memory) fn list_memory_facts_conn(
    conn: &Connection,
    scope_filter: Option<&str>,
    status_filter: Option<&str>,
    limit: usize,
) -> Result<Vec<MemoryFactRow>, MemoryError> {
    let clamped = limit.clamp(1, 200) as i64;
    let scope_param = scope_filter.map(str::trim).filter(|s| !s.is_empty());
    let status_param = status_filter
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("ALL"))
        .map(|s| s.to_ascii_uppercase());
    let mut stmt = conn.prepare(
        "SELECT fact_id
         FROM memory_facts
         WHERE (?1 IS NULL OR scope = ?1)
           AND (?2 IS NULL OR status = ?2)
         ORDER BY
           CASE status
             WHEN 'CONTESTED' THEN 0
             WHEN 'ACTIVE' THEN 1
             WHEN 'SUPERSEDED' THEN 2
             ELSE 3
           END ASC,
           updated_at DESC
         LIMIT ?3",
    )?;
    let ids: Vec<String> = stmt
        .query_map(params![scope_param, status_param, clamped], |r| r.get(0))?
        .collect::<Result<Vec<_>, _>>()?;
    let mut rows = Vec::with_capacity(ids.len());
    for fid in ids {
        if let Some(row) = hydrate_fact_row_in_conn(conn, &fid)? {
            rows.push(row);
        }
    }
    Ok(rows)
}

fn compute_epistemic_badge(fact: &MemoryFactRow) -> EpistemicBadge {
    match fact.status.as_str() {
        "SUPERSEDED" => {
            let by_val = fact
                .superseded_by_value
                .clone()
                .unwrap_or_else(|| "newer record".to_string());
            let since = fact
                .superseded_by_valid_from_ms
                .or(fact.valid_to_ms)
                .map(format_epoch_ym)
                .unwrap_or_default();
            EpistemicBadge::OutdatedSuperseded {
                by_value: by_val,
                since_date: since,
            }
        }
        "CONTESTED" => EpistemicBadge::UnverifiedGossip,
        _ => {
            if fact.has_self_authority {
                EpistemicBadge::CurrentSelfVerified
            } else {
                EpistemicBadge::CurrentCorroborated
            }
        }
    }
}

/// Lightweight deterministic bilingual detector of explicit factual attribute queries for
/// System 0 `[NO_RECORDED_FACT_FOR: <predicate>]` abstention badges (RFC-0005 §3.3).
pub fn detect_queried_predicate(text: &str) -> Option<&'static str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let is_question = trimmed.contains('?')
        || trimmed.contains('？')
        || trimmed.contains("哪")
        || trimmed.contains("什么")
        || trimmed.contains("啥")
        || trimmed.contains("几")
        || trimmed.contains("吗")
        || trimmed.contains("是不是")
        || trimmed.contains("有没有")
        || lower.starts_with("where ")
        || lower.starts_with("what ")
        || lower.starts_with("who ")
        || lower.starts_with("when ")
        || lower.starts_with("does ")
        || lower.starts_with("is ")
        || lower.starts_with("do ")
        || lower.contains("remember ");
    if !is_question {
        return None;
    }
    if trimmed.contains("过敏") || trimmed.contains("忌口") || lower.contains("allerg") {
        return Some("allergic_to");
    }
    if trimmed.contains("住哪")
        || trimmed.contains("住在")
        || trimmed.contains("搬去")
        || trimmed.contains("搬到")
        || trimmed.contains("定居")
        || lower.contains("live in")
        || lower.contains("lives in")
        || lower.contains("where does") && lower.contains("live")
        || lower.contains("moved to")
    {
        return Some("lives_in");
    }
    if trimmed.contains("生日") || lower.contains("birthday") {
        return Some("birthday");
    }
    if trimmed.contains("工作")
        || trimmed.contains("公司")
        || trimmed.contains("职业")
        || lower.contains("work at")
        || lower.contains("works at")
        || lower.contains("job")
        || lower.contains("company")
    {
        return Some("works_at");
    }
    if trimmed.contains("宠物")
        || trimmed.contains("养猫")
        || trimmed.contains("养狗")
        || lower.contains("pet")
    {
        return Some("has_pet");
    }
    if trimmed.contains("时区") || lower.contains("timezone") || lower.contains("time zone") {
        return Some("timezone");
    }
    if trimmed.contains("最喜欢") || lower.contains("favorite") || lower.contains("favourite") {
        return Some("favorite");
    }
    None
}

/// Renders deterministic Zone 4 `<recalled_facts>` with epistemic & premise-check badges
/// (`<0.5ms`, zero LLM calls, strict XML escaping, bounded character budget).
pub fn render_zone4_recalled_facts(result: &FactRecallResult) -> Option<String> {
    if result.facts.is_empty() && result.missing_predicate_hint.is_none() {
        return None;
    }
    let mut lines: Vec<String> = Vec::new();
    let mut used_chars = 0usize;

    for item in &result.facts {
        let f = &item.fact;
        let badge = item.badge.render();
        let time_desc = match (f.status.as_str(), f.valid_to_ms) {
            ("SUPERSEDED", Some(vto)) => {
                format!(
                    "{}..{}",
                    format_epoch_ym(f.valid_from_ms),
                    format_epoch_ym(vto)
                )
            }
            _ => format!("since {}", format_epoch_ym(f.valid_from_ms)),
        };
        let ev_part = f
            .evidence_seqs
            .last()
            .map(|s| format!(", ev:{s}"))
            .unwrap_or_default();
        let line = format!(
            "- {badge} {} {}: {} ({time_desc}{ev_part})",
            escape_xml_text(&f.subject_entity),
            escape_xml_text(&f.predicate),
            escape_xml_text(&f.object_value),
        );
        let len = line.chars().count();
        if used_chars + len > MAX_ZONE4_FACTS_CHARS && !lines.is_empty() {
            break;
        }
        used_chars += len + 1;
        lines.push(line);
    }

    if let Some(missing) = result.missing_predicate_hint.as_deref() {
        let line = format!("- [NO_RECORDED_FACT_FOR: {}]", escape_xml_text(missing));
        lines.push(line);
    }

    if lines.is_empty() {
        return None;
    }

    Some(format!(
        "<recalled_facts temporal_scope=\"{}\">\n{}\n</recalled_facts>",
        result.temporal_scope.as_str(),
        lines.join("\n")
    ))
}

impl ScopedMemoryStore {
    /// Returns the monotonic in-process fact generation counter (bumped on every fact write,
    /// admin mutation, alias update, or recall rollback).
    pub fn fact_generation(&self) -> u64 {
        self.fact_gen.load(Ordering::Acquire)
    }

    /// Registers or updates an entity alias inside `scope` (rejected if policy-violating or
    /// colliding with a different group member's `actor_aliases`).
    pub fn upsert_entity_alias(
        &self,
        scope: &ActiveScope,
        alias: &str,
        canonical_entity: &str,
        forbidden_terms: &[String],
        now_ts: i64,
    ) -> Result<bool, MemoryError> {
        let scope_key = scope.to_key();
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let changed = upsert_entity_alias_in_tx(
            &tx,
            &scope_key,
            alias,
            canonical_entity,
            None,
            forbidden_terms,
            now_ts,
        )?;
        tx.commit()?;
        if changed {
            self.fact_gen.fetch_add(1, Ordering::AcqRel);
        }
        Ok(changed)
    }

    /// Commits a batch of structured `FactOpInput` + `EntityAliasInput` atomically inside one SQLite
    /// transaction with:
    /// 1. Pre-insert persona-override & normalized `forbiddenTerms` filtering.
    /// 2. In-Flight Recall Resurrection Guard (`recalled_at IS NULL` & no `recall_tombstones`).
    /// 3. Sybil-proof A-MemGuard quorum derived strictly from `memory_fact_evidence`.
    /// 4. Bi-temporal `single`-cardinality superseding while preserving `is_pinned == 1` locks.
    pub fn apply_fact_ops_batch(
        &self,
        scope: &ActiveScope,
        ops: &[FactOpInput],
        aliases: &[EntityAliasInput],
        forbidden_terms: &[String],
        now_ts: i64,
    ) -> Result<FactBatchSummary, MemoryError> {
        if ops.is_empty() && aliases.is_empty() {
            return Ok(FactBatchSummary::default());
        }
        let scope_key = scope.to_key();
        let mut summary = FactBatchSummary::default();
        let mut mutated = false;

        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;

        for alias in aliases {
            let alias_ev = verify_evidence_in_tx(
                &tx,
                &scope_key,
                &alias.evidence_seqs,
                &alias.evidence_event_ids,
            )?;
            if upsert_entity_alias_in_tx(
                &tx,
                &scope_key,
                &alias.alias,
                &alias.canonical_entity,
                Some(&alias_ev),
                forbidden_terms,
                now_ts,
            )? {
                summary.aliases_upserted += 1;
                mutated = true;
            }
        }

        for op in ops {
            let obj_value = sanitize_single_line(&op.object_value, MAX_OBJECT_VALUE_CHARS);
            let combined_policy_check = format!(
                "{} {} {} {}",
                op.subject,
                op.predicate,
                op.object_entity.as_deref().unwrap_or(""),
                obj_value
            );
            if obj_value.is_empty()
                || crate::persona::is_persona_override_directive(&obj_value)
                || crate::persona::is_persona_override_directive(&combined_policy_check)
                || crate::persona::text_hits_forbidden_terms(
                    &combined_policy_check,
                    forbidden_terms,
                )
            {
                summary.dropped_policy += 1;
                continue;
            }
            let Some(predicate) = normalize_predicate(&op.predicate) else {
                summary.dropped_policy += 1;
                continue;
            };
            let Some(subject_entity) =
                resolve_canonical_entity_in_conn(&tx, &scope_key, &op.subject)?
            else {
                summary.dropped_policy += 1;
                continue;
            };
            let object_entity = match op
                .object_entity
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(raw_obj) => resolve_canonical_entity_in_conn(&tx, &scope_key, raw_obj)?,
                None => None,
            };

            // In-Flight Recall Resurrection Guard: verify every cited event directly in `events`
            // and `recall_tombstones`, extracting authoritative `(actor_id, trust_tier, is_forwarded, ts)`.
            let verified =
                verify_evidence_in_tx(&tx, &scope_key, &op.evidence_seqs, &op.evidence_event_ids)?;
            if verified.is_empty() {
                summary.dropped_recalled += 1;
                continue;
            }

            let valid_from_ms = op
                .valid_from_ms
                .or_else(|| {
                    op.valid_from_iso
                        .as_deref()
                        .and_then(|s| parse_iso_to_epoch_ms(s, false).ok())
                })
                .unwrap_or_else(|| {
                    verified
                        .iter()
                        .map(|e| e.ts)
                        .max()
                        .filter(|&t| t > 0)
                        .unwrap_or(now_ts)
                });
            let valid_to_ms = op.valid_to_ms.or_else(|| {
                op.valid_to_iso
                    .as_deref()
                    .and_then(|s| parse_iso_to_epoch_ms(s, true).ok())
            });
            let confidence = op.confidence.clamp(0.05, 1.0);
            let card_str = op.cardinality.as_str();
            let obj_val_norm = obj_value.to_lowercase();

            // Check for an existing non-revoked, non-superseded matching fact for corroboration/dedup.
            let existing_match = {
                struct ExistingFactCand {
                    fact_id: String,
                    status: String,
                    is_pinned: bool,
                    valid_from_ms: i64,
                    valid_to_ms: Option<i64>,
                    object_entity: Option<String>,
                    object_value: String,
                }
                let mut stmt = tx.prepare(
                    "SELECT fact_id, status, is_pinned, valid_from_ms, valid_to_ms, object_entity, object_value
                     FROM memory_facts
                     WHERE scope = ?1
                       AND subject_entity = ?2
                       AND predicate = ?3
                       AND status IN ('ACTIVE', 'CONTESTED')
                     ORDER BY CASE status WHEN 'ACTIVE' THEN 0 ELSE 1 END, updated_at DESC",
                )?;
                let candidates: Vec<ExistingFactCand> = stmt
                    .query_map(params![scope_key, subject_entity, predicate], |r| {
                        Ok(ExistingFactCand {
                            fact_id: r.get(0)?,
                            status: r.get(1)?,
                            is_pinned: r.get::<_, i64>(2)? != 0,
                            valid_from_ms: r.get(3)?,
                            valid_to_ms: r.get(4)?,
                            object_entity: r.get(5)?,
                            object_value: r.get(6)?,
                        })
                    })?
                    .collect::<Result<Vec<_>, _>>()?;
                candidates.into_iter().find(|c| {
                    (object_entity.is_some() && c.object_entity == object_entity)
                        || c.object_value.trim().to_lowercase() == obj_val_norm
                })
            };

            if let Some(existing) = existing_match {
                let fact_id = existing.fact_id;
                let prev_status = existing.status;
                let is_pinned = existing.is_pinned;
                let existing_vf = existing.valid_from_ms;
                let existing_vto = existing.valid_to_ms;
                if op.op == FactOpKind::Contest {
                    // Demote an existing non-pinned ACTIVE fact only when contesting evidence has
                    // self or trusted authority (prevents single-actor troll DoS against verified facts).
                    let contest_has_authority = verified.iter().any(|ev| {
                        !ev.is_forwarded
                            && (subject_entity == format!("@{}", ev.actor_id)
                                || matches!(ev.actor_tier, TrustTier::Trusted | TrustTier::Owner))
                    });
                    if !is_pinned && prev_status == "ACTIVE" && contest_has_authority {
                        tx.execute(
                            "UPDATE memory_facts SET status = 'CONTESTED', valid_to_ms = NULL, updated_at = ?1
                             WHERE scope = ?2 AND fact_id = ?3",
                            params![now_ts, scope_key, fact_id],
                        )?;
                        if op.cardinality == FactCardinality::Single {
                            relink_single_cardinality_chain_in_tx(
                                &tx,
                                &scope_key,
                                &fact_id,
                                &subject_entity,
                                &predicate,
                                now_ts,
                            )?;
                        }
                        if self.firewall.is_verified_owner_private_scope(scope)
                            && verified
                                .iter()
                                .any(|ev| !ev.is_forwarded && ev.actor_tier == TrustTier::Owner)
                        {
                            let origin_owner_tag = format!("@{}", scope.id());
                            let canon_subject = if subject_entity == origin_owner_tag {
                                "@owner".to_string()
                            } else {
                                subject_entity.clone()
                            };
                            if let Some(canon_fid) = tx
                                .query_row(
                                    "SELECT fact_id FROM memory_facts
                                     WHERE scope = 'owner/canonical'
                                       AND subject_entity = ?1
                                       AND predicate = ?2
                                       AND LOWER(TRIM(object_value)) = LOWER(TRIM(?3))
                                       AND status = 'ACTIVE'
                                       AND is_pinned = 0
                                     ORDER BY updated_at DESC LIMIT 1",
                                    params![canon_subject, predicate, obj_value],
                                    |r| r.get::<_, String>(0),
                                )
                                .optional()?
                            {
                                tx.execute(
                                    "UPDATE memory_facts
                                     SET status = 'CONTESTED', valid_to_ms = NULL, updated_at = ?1
                                     WHERE scope = 'owner/canonical' AND fact_id = ?2",
                                    params![now_ts, canon_fid],
                                )?;
                                if op.cardinality == FactCardinality::Single {
                                    relink_single_cardinality_chain_in_tx(
                                        &tx,
                                        "owner/canonical",
                                        &canon_fid,
                                        &canon_subject,
                                        &predicate,
                                        now_ts,
                                    )?;
                                }
                            }
                        }
                        summary.contested += 1;
                        mutated = true;
                    }
                    continue;
                }

                for ev in &verified {
                    tx.execute(
                        "INSERT OR IGNORE INTO memory_fact_evidence
                           (scope, fact_id, event_id, actor_id, actor_tier, is_forwarded, event_seq, seen_at)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                        params![
                            scope_key,
                            fact_id,
                            ev.event_id,
                            ev.actor_id,
                            ev.actor_tier.as_str(),
                            i64::from(ev.is_forwarded),
                            ev.seq,
                            ev.ts,
                        ],
                    )?;
                }
                let quorum =
                    compute_fact_quorum_in_conn(&tx, &scope_key, &fact_id, &subject_entity)?;
                let origin_tier_str = if quorum.highest_tier >= TrustTier::Member {
                    quorum.highest_tier.as_str()
                } else {
                    verified[0].actor_tier.as_str()
                };
                if prev_status == "CONTESTED" && quorum.meets_quorum(is_pinned) {
                    let eff_vto = existing_vto.or(valid_to_ms);
                    let promo = promote_quorum_verified_fact_in_tx(
                        &tx,
                        &scope_key,
                        &fact_id,
                        &subject_entity,
                        &predicate,
                        op.cardinality,
                        existing_vf,
                        eff_vto,
                        origin_tier_str,
                        confidence,
                        now_ts,
                    )?;
                    summary.superseded += promo.superseded_count;
                } else {
                    tx.execute(
                        "UPDATE memory_facts
                         SET confidence = MAX(confidence, ?1),
                             origin_tier = ?2,
                             updated_at = ?3
                         WHERE scope = ?4 AND fact_id = ?5",
                        params![confidence, origin_tier_str, now_ts, scope_key, fact_id],
                    )?;
                }
                if self.firewall.is_verified_owner_private_scope(scope)
                    && quorum.highest_tier == TrustTier::Owner
                    && quorum.meets_quorum(is_pinned)
                {
                    let origin_owner_tag = format!("@{}", scope.id());
                    let canon_subject = if subject_entity == origin_owner_tag {
                        "@owner".to_string()
                    } else {
                        subject_entity.clone()
                    };
                    let canon_obj_entity = object_entity.as_ref().map(|oe| {
                        if oe == &origin_owner_tag {
                            "@owner".to_string()
                        } else {
                            oe.clone()
                        }
                    });
                    mirror_owner_fact_into_canonical_in_tx(
                        &tx,
                        &scope_key,
                        &canon_subject,
                        &predicate,
                        canon_obj_entity.as_deref(),
                        &obj_value,
                        op.cardinality,
                        existing_vf,
                        existing_vto.or(valid_to_ms),
                        confidence,
                        &verified,
                        now_ts,
                    )?;
                }
                summary.corroborated += 1;
                mutated = true;
                continue;
            }

            // Brand-new fact row: insert initially as `CONTESTED`, attach evidence, then evaluate
            // A-MemGuard quorum strictly from `memory_fact_evidence`.
            let fact_id = generate_unique_fact_id(&tx)?;
            let initial_origin = verified
                .iter()
                .map(|e| e.actor_tier)
                .max()
                .unwrap_or(TrustTier::Member);
            let clamped_vto = valid_to_ms.map(|vto| vto.max(valid_from_ms));
            tx.execute(
                "INSERT INTO memory_facts
                   (fact_id, scope, subject_entity, predicate, object_entity, object_value,
                    cardinality, status, valid_from_ms, valid_to_ms, ingested_at_ms,
                    superseded_by, confidence, origin_tier, is_pinned, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'CONTESTED', ?8, ?9, ?10, NULL, ?11, ?12, 0, ?13)",
                params![
                    fact_id,
                    scope_key,
                    subject_entity,
                    predicate,
                    object_entity,
                    obj_value,
                    card_str,
                    valid_from_ms,
                    clamped_vto,
                    now_ts,
                    confidence,
                    initial_origin.as_str(),
                    now_ts,
                ],
            )?;
            for ev in &verified {
                tx.execute(
                    "INSERT OR IGNORE INTO memory_fact_evidence
                       (scope, fact_id, event_id, actor_id, actor_tier, is_forwarded, event_seq, seen_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                    params![
                        scope_key,
                        fact_id,
                        ev.event_id,
                        ev.actor_id,
                        ev.actor_tier.as_str(),
                        i64::from(ev.is_forwarded),
                        ev.seq,
                        ev.ts,
                    ],
                )?;
            }

            let quorum = compute_fact_quorum_in_conn(&tx, &scope_key, &fact_id, &subject_entity)?;
            if op.op != FactOpKind::Contest && quorum.meets_quorum(false) {
                let promo = promote_quorum_verified_fact_in_tx(
                    &tx,
                    &scope_key,
                    &fact_id,
                    &subject_entity,
                    &predicate,
                    op.cardinality,
                    valid_from_ms,
                    clamped_vto,
                    quorum.highest_tier.as_str(),
                    confidence,
                    now_ts,
                )?;
                match promo.final_status {
                    FactStatus::Active => {
                        summary.asserted += 1;
                        summary.superseded += promo.superseded_count;
                    }
                    FactStatus::Superseded => {
                        summary.superseded += 1;
                    }
                    FactStatus::Contested | FactStatus::Revoked => {
                        summary.contested += 1;
                    }
                }
                // Cross-platform Owner Canonical mirroring (RFC-0005 §6.1):
                // When a verified Owner `private/*` DM asserts/updates a self-verified Owner fact,
                // mirror it into `scope = 'owner/canonical'` (normalizing `@<platform_owner_id>` -> `@owner`
                // and keying evidence as `<origin_scope>::<event_id>`) so ALL Owner private/* platforms
                // share distilled facts AND recalling the source event atomically rolls back both!
                if self.firewall.is_verified_owner_private_scope(scope)
                    && matches!(
                        promo.final_status,
                        FactStatus::Active | FactStatus::Superseded
                    )
                    && quorum.highest_tier == TrustTier::Owner
                {
                    let origin_owner_tag = format!("@{}", scope.id());
                    let canon_subject = if subject_entity == origin_owner_tag {
                        "@owner".to_string()
                    } else {
                        subject_entity.clone()
                    };
                    let canon_obj_entity = object_entity.as_ref().map(|oe| {
                        if oe == &origin_owner_tag {
                            "@owner".to_string()
                        } else {
                            oe.clone()
                        }
                    });
                    mirror_owner_fact_into_canonical_in_tx(
                        &tx,
                        &scope_key,
                        &canon_subject,
                        &predicate,
                        canon_obj_entity.as_deref(),
                        &obj_value,
                        op.cardinality,
                        valid_from_ms,
                        clamped_vto,
                        confidence,
                        &verified,
                        now_ts,
                    )?;
                }
            } else {
                summary.contested += 1;
            }
            mutated = true;
        }

        tx.commit()?;
        if mutated {
            self.fact_gen.fetch_add(1, Ordering::AcqRel);
            self.wiki_dirty_notify.notify_one();
        }
        Ok(summary)
    }

    /// Reads facts for inspection or tests (uses the WAL read-only pool).
    pub fn list_memory_facts(
        &self,
        scope_filter: Option<&str>,
        status_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryFactRow>, MemoryError> {
        self.with_read_conn(|conn| list_memory_facts_conn(conn, scope_filter, status_filter, limit))
    }

    /// Looks up a single fact by `fact_id` (WAL read-only pool).
    pub fn get_memory_fact(&self, fact_id: &str) -> Result<Option<MemoryFactRow>, MemoryError> {
        self.with_read_conn(|conn| Ok(hydrate_fact_row_in_conn(conn, fact_id)?))
    }

    /// Operator WebUI mutation for `Confirm | Pin | Unpin | Revoke | Supersede`, preserving
    /// `single`-cardinality invariants, cleaning Stage B embeddings on revoke, and bumping `fact_gen`.
    pub fn admin_update_memory_fact(
        &self,
        fact_id: &str,
        action: FactAdminAction,
        now_ts: i64,
    ) -> Result<Option<FactAdminMutationResult>, MemoryError> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;

        struct AdminTargetRow {
            scope_key: String,
            subject_entity: String,
            predicate: String,
            cardinality: String,
            status: String,
            valid_from_ms: i64,
            is_pinned_i: i64,
        }
        let existing: Option<AdminTargetRow> = tx
            .query_row(
                "SELECT scope, subject_entity, predicate, cardinality, status, valid_from_ms, is_pinned
                 FROM memory_facts
                 WHERE fact_id = ?1",
                params![fact_id],
                |r| {
                    Ok(AdminTargetRow {
                        scope_key: r.get(0)?,
                        subject_entity: r.get(1)?,
                        predicate: r.get(2)?,
                        cardinality: r.get(3)?,
                        status: r.get(4)?,
                        valid_from_ms: r.get(5)?,
                        is_pinned_i: r.get(6)?,
                    })
                },
            )
            .optional()?;
        let Some(AdminTargetRow {
            scope_key,
            subject_entity,
            predicate,
            cardinality,
            status,
            valid_from_ms,
            is_pinned_i,
        }) = existing
        else {
            return Ok(None);
        };
        let is_single = cardinality == "single";

        let result = match action {
            FactAdminAction::Confirm => {
                if is_single
                    && has_other_pinned_active_single(
                        &tx,
                        &scope_key,
                        &subject_entity,
                        &predicate,
                        fact_id,
                    )?
                {
                    return Err(MemoryError::PolicyViolation(
                        "another pinned fact is active for this subject+predicate; unpin it first"
                            .to_string(),
                    ));
                }
                tx.execute(
                    "UPDATE memory_facts
                     SET status = 'ACTIVE', valid_to_ms = NULL, superseded_by = NULL,
                         origin_tier = 'OWNER', updated_at = ?1
                     WHERE fact_id = ?2",
                    params![now_ts, fact_id],
                )?;
                if is_single {
                    supersede_other_active_singles(
                        &tx,
                        &scope_key,
                        &subject_entity,
                        &predicate,
                        fact_id,
                        valid_from_ms,
                        now_ts,
                    )?;
                }
                FactAdminMutationResult {
                    fact_id: fact_id.to_string(),
                    new_fact_id: None,
                    status: "ACTIVE".to_string(),
                    is_pinned: is_pinned_i != 0,
                }
            }
            FactAdminAction::Pin => {
                if is_single
                    && has_other_pinned_active_single(
                        &tx,
                        &scope_key,
                        &subject_entity,
                        &predicate,
                        fact_id,
                    )?
                {
                    return Err(MemoryError::PolicyViolation(
                        "another pinned fact is active for this subject+predicate; unpin it first"
                            .to_string(),
                    ));
                }
                tx.execute(
                    "UPDATE memory_facts
                     SET is_pinned = 1, status = 'ACTIVE', valid_to_ms = NULL,
                         superseded_by = NULL, origin_tier = 'OWNER', updated_at = ?1
                     WHERE fact_id = ?2",
                    params![now_ts, fact_id],
                )?;
                if is_single {
                    supersede_other_active_singles(
                        &tx,
                        &scope_key,
                        &subject_entity,
                        &predicate,
                        fact_id,
                        valid_from_ms,
                        now_ts,
                    )?;
                }
                FactAdminMutationResult {
                    fact_id: fact_id.to_string(),
                    new_fact_id: None,
                    status: "ACTIVE".to_string(),
                    is_pinned: true,
                }
            }
            FactAdminAction::Unpin => {
                tx.execute(
                    "UPDATE memory_facts SET is_pinned = 0, updated_at = ?1 WHERE fact_id = ?2",
                    params![now_ts, fact_id],
                )?;
                let mut next_status = status.clone();
                if status == "ACTIVE" {
                    let q = compute_fact_quorum_in_conn(&tx, &scope_key, fact_id, &subject_entity)?;
                    if !q.meets_quorum(false) {
                        next_status = "CONTESTED".to_string();
                        tx.execute(
                            "UPDATE memory_facts SET status = 'CONTESTED', updated_at = ?1
                             WHERE fact_id = ?2",
                            params![now_ts, fact_id],
                        )?;
                        if is_single {
                            relink_single_cardinality_chain_in_tx(
                                &tx,
                                &scope_key,
                                fact_id,
                                &subject_entity,
                                &predicate,
                                now_ts,
                            )?;
                        }
                    }
                }
                FactAdminMutationResult {
                    fact_id: fact_id.to_string(),
                    new_fact_id: None,
                    status: next_status,
                    is_pinned: false,
                }
            }
            FactAdminAction::Revoke => {
                tx.execute(
                    "UPDATE memory_facts
                     SET is_pinned = 0, status = 'REVOKED', updated_at = ?1
                     WHERE fact_id = ?2",
                    params![now_ts, fact_id],
                )?;
                tx.execute(
                    "DELETE FROM memory_embeddings
                     WHERE scope = ?1 AND source_kind = 'fact' AND source_key = ?2",
                    params![scope_key, fact_id],
                )?;
                if is_single {
                    relink_single_cardinality_chain_in_tx(
                        &tx,
                        &scope_key,
                        fact_id,
                        &subject_entity,
                        &predicate,
                        now_ts,
                    )?;
                }
                FactAdminMutationResult {
                    fact_id: fact_id.to_string(),
                    new_fact_id: None,
                    status: "REVOKED".to_string(),
                    is_pinned: false,
                }
            }
            FactAdminAction::Supersede {
                replacement_value,
                replacement_object_entity,
                valid_from_ms: custom_vf,
            } => {
                let clean_val = sanitize_single_line(&replacement_value, MAX_OBJECT_VALUE_CHARS);
                if clean_val.is_empty() || crate::persona::is_persona_override_directive(&clean_val)
                {
                    return Err(MemoryError::PolicyViolation(
                        "replacement_value must be non-empty and policy-compliant".to_string(),
                    ));
                }
                let new_obj_entity = match replacement_object_entity
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(raw) => resolve_canonical_entity_in_conn(&tx, &scope_key, raw)?,
                    None => None,
                };
                let new_vf = custom_vf.unwrap_or(now_ts);
                let new_id = generate_unique_fact_id(&tx)?;
                tx.execute(
                    "INSERT INTO memory_facts
                       (fact_id, scope, subject_entity, predicate, object_entity, object_value,
                        cardinality, status, valid_from_ms, valid_to_ms, ingested_at_ms,
                        superseded_by, confidence, origin_tier, is_pinned, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'ACTIVE', ?8, NULL, ?9, NULL, 1.0, 'OWNER', 1, ?9)",
                    params![
                        new_id,
                        scope_key,
                        subject_entity,
                        predicate,
                        new_obj_entity,
                        clean_val,
                        cardinality,
                        new_vf,
                        now_ts,
                    ],
                )?;
                // Explicitly supersede target fact (clearing pin on the explicitly superseded row).
                tx.execute(
                    "UPDATE memory_facts
                     SET is_pinned = 0, status = 'SUPERSEDED', superseded_by = ?1,
                         valid_to_ms = ?2, updated_at = ?3
                     WHERE fact_id = ?4",
                    params![new_id, new_vf, now_ts, fact_id],
                )?;
                if is_single {
                    supersede_other_active_singles(
                        &tx,
                        &scope_key,
                        &subject_entity,
                        &predicate,
                        &new_id,
                        new_vf,
                        now_ts,
                    )?;
                }
                FactAdminMutationResult {
                    fact_id: fact_id.to_string(),
                    new_fact_id: Some(new_id),
                    status: "SUPERSEDED".to_string(),
                    is_pinned: false,
                }
            }
        };

        tx.commit()?;
        self.fact_gen.fetch_add(1, Ordering::AcqRel);
        self.wiki_dirty_notify.notify_one();
        Ok(Some(result))
    }

    /// Indexed 2-hop SQLite CTE + lexical + optional Stage B dense `i8` cosine RRF recall
    /// over `memory_facts` running strictly on the WAL read-only pool (`with_read_conn`).
    pub fn recall_facts_with_options(
        &self,
        active_scope: &ActiveScope,
        query_text: &str,
        seed_actor_ids: &[String],
        dense_query: Option<&DenseQueryVector>,
        opts: &FactRecallOptions,
    ) -> Result<FactRecallResult, MemoryError> {
        if opts.limit == 0 {
            return Ok(FactRecallResult {
                temporal_scope: opts.temporal_scope,
                facts: Vec::new(),
                missing_predicate_hint: None,
            });
        }
        let allowed_scopes: Vec<String> = self
            .firewall
            .allowed_read_scopes(active_scope)
            .into_iter()
            .map(|s| s.to_key())
            .collect();
        let is_owner_canonical_allowed = allowed_scopes.iter().any(|s| s == "owner/canonical");
        let s0 = allowed_scopes.first().cloned().unwrap_or_default();
        let s1 = allowed_scopes.get(1).cloned().unwrap_or_else(|| s0.clone());
        let s2 = allowed_scopes.get(2).cloned().unwrap_or_else(|| s1.clone());

        let segmented = self.segment_text(query_text);
        let query_terms = extract_fact_query_terms(query_text, &segmented);
        let query_lower = query_text.to_lowercase();
        let effective_dense = if opts.as_of_seq.is_some() {
            None
        } else {
            dense_query
        };

        self.with_read_conn(|conn| {
            // 1. Seed entity resolution: explicit `@actor_id`, `actor_aliases`, `entity_aliases`
            //    (prioritized in deterministic order), active/mentioned speakers, and term slugs.
            let mut seed_entities: Vec<String> = Vec::new();
            let mut seed_set: HashSet<String> = HashSet::new();
            let mut explicit_query_entities: HashSet<String> = HashSet::new();
            let mut push_seed = |entity: String, is_explicit: bool| {
                if is_explicit {
                    explicit_query_entities.insert(entity.clone());
                }
                if seed_entities.len() < 12 && seed_set.insert(entity.clone()) {
                    seed_entities.push(entity);
                }
            };

            for token in query_text.split_whitespace() {
                if let Some(rest) = token.strip_prefix('@') {
                    let clean = rest.trim_matches(|c: char| {
                        !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
                    });
                    if is_safe_actor_id(clean) {
                        push_seed(format!("@{clean}"), true);
                    }
                }
            }
            // Match `actor_aliases` & `entity_aliases` deterministically by `(desc length, asc alias)`.
            {
                let mut alias_stmt = conn.prepare(
                    "SELECT actor_id, alias_norm FROM actor_aliases
                     WHERE scope IN (?1, ?2)
                     ORDER BY LENGTH(alias_norm) DESC, alias_norm ASC",
                )?;
                let mut matched_by_alias: std::collections::BTreeMap<
                    (std::cmp::Reverse<usize>, String),
                    BTreeSet<String>,
                > = std::collections::BTreeMap::new();
                let a_rows = alias_stmt.query_map(params![s0, s1], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })?;
                for row in a_rows {
                    let (aid, alias_norm) = row?;
                    if alias_matches_query(&query_lower, &alias_norm) {
                        let key = (std::cmp::Reverse(alias_norm.chars().count()), alias_norm);
                        matched_by_alias.entry(key).or_default().insert(aid);
                    }
                }
                for (_, aids) in matched_by_alias {
                    if aids.len() == 1
                        && let Some(aid) = aids.into_iter().next()
                        && is_safe_actor_id(&aid)
                    {
                        push_seed(format!("@{aid}"), true);
                    }
                }

                let mut ent_stmt = conn.prepare(
                    "SELECT alias_norm, canonical_entity FROM entity_aliases
                     WHERE scope IN (?1, ?2, ?3)
                     ORDER BY LENGTH(alias_norm) DESC, alias_norm ASC",
                )?;
                let e_rows = ent_stmt.query_map(params![s0, s1, s2], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })?;
                for row in e_rows {
                    let (alias_norm, canon) = row?;
                    if canon.starts_with("entity:") && alias_matches_query(&query_lower, &alias_norm)
                    {
                        push_seed(canon, true);
                    }
                }
            }
            for aid in seed_actor_ids {
                let clean = aid.trim().trim_start_matches('@');
                if is_safe_actor_id(clean) {
                    push_seed(format!("@{clean}"), false);
                }
            }
            if is_owner_canonical_allowed {
                push_seed("@owner".to_string(), false);
            }
            for term in &query_terms {
                if let Some(slug) = slugify_entity(term) {
                    push_seed(format!("entity:{slug}"), false);
                }
            }

            // 2. Channel 1: 2-hop indexed SQLite CTE over `(subject_entity <-> object_entity)`.
            let mut graph_hits: Vec<(String, u8)> = Vec::new();
            if !seed_entities.is_empty() {
                let placeholders = (0..seed_entities.len())
                    .map(|i| format!("(?{})", i + 4))
                    .collect::<Vec<_>>()
                    .join(", ");
                let sql = format!(
                    "WITH
                     seeds(entity) AS (VALUES {placeholders}),
                     hop1_facts AS (
                       SELECT f.fact_id, f.subject_entity, f.object_entity, f.status
                       FROM memory_facts f
                       WHERE f.scope IN (?1, ?2, ?3) AND f.status != 'REVOKED'
                         AND f.subject_entity IN (SELECT entity FROM seeds)
                       UNION
                       SELECT f.fact_id, f.subject_entity, f.object_entity, f.status
                       FROM memory_facts f
                       WHERE f.scope IN (?1, ?2, ?3) AND f.status != 'REVOKED'
                         AND f.object_entity IN (SELECT entity FROM seeds)
                     ),
                     hop1_neighbors(entity) AS (
                       SELECT object_entity FROM hop1_facts
                       WHERE status = 'ACTIVE' AND object_entity IS NOT NULL
                       UNION
                       SELECT subject_entity FROM hop1_facts
                       WHERE status = 'ACTIVE'
                     ),
                     hop2_facts AS (
                       SELECT f.fact_id
                       FROM memory_facts f
                       WHERE f.scope IN (?1, ?2, ?3) AND f.status != 'REVOKED'
                         AND f.subject_entity IN (SELECT entity FROM hop1_neighbors)
                       UNION
                       SELECT f.fact_id
                       FROM memory_facts f
                       WHERE f.scope IN (?1, ?2, ?3) AND f.status != 'REVOKED'
                         AND f.object_entity IN (SELECT entity FROM hop1_neighbors)
                     )
                     SELECT fact_id, 1 AS hop FROM hop1_facts
                     UNION ALL
                     SELECT fact_id, 2 AS hop FROM hop2_facts
                     WHERE fact_id NOT IN (SELECT fact_id FROM hop1_facts)
                     LIMIT 64"
                );
                let mut dyn_params: Vec<rusqlite::types::Value> =
                    Vec::with_capacity(3 + seed_entities.len());
                dyn_params.push(rusqlite::types::Value::Text(s0.clone()));
                dyn_params.push(rusqlite::types::Value::Text(s1.clone()));
                dyn_params.push(rusqlite::types::Value::Text(s2.clone()));
                for seed in &seed_entities {
                    dyn_params.push(rusqlite::types::Value::Text(seed.clone()));
                }
                let mut stmt = conn.prepare(&sql)?;
                let rows = stmt.query_map(rusqlite::params_from_iter(dyn_params), |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u8))
                })?;
                for row in rows {
                    graph_hits.push(row?);
                }
            }

            // 3. Channel 2: Lexical overlap over bounded scope facts (prioritizing ACTIVE first so
            //    older ACTIVE facts are never displaced by newer CONTESTED/SUPERSEDED rows).
            let mut lex_hits: Vec<(String, f64)> = Vec::new();
            if !query_terms.is_empty() {
                let mut lex_stmt = conn.prepare(
                    "SELECT fact_id, subject_entity, predicate, COALESCE(object_entity, ''), object_value
                     FROM memory_facts
                     WHERE scope IN (?1, ?2, ?3) AND status != 'REVOKED'
                     ORDER BY
                       CASE status
                         WHEN 'ACTIVE' THEN 0
                         WHEN 'SUPERSEDED' THEN 1
                         ELSE 2
                       END ASC,
                       updated_at DESC
                     LIMIT 256",
                )?;
                let rows = lex_stmt.query_map(params![s0, s1, s2], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                    ))
                })?;
                for row in rows {
                    let (fid, subj, pred, obj_e, obj_v) = row?;
                    let hay = format!("{subj} {pred} {obj_e} {obj_v}").to_lowercase();
                    let matched = query_terms
                        .iter()
                        .filter(|t| hay.contains(t.as_str()))
                        .count();
                    if matched > 0 {
                        let pred_bonus = if query_terms
                            .iter()
                            .any(|t| pred.contains(t.as_str()))
                        {
                            0.5
                        } else {
                            0.0
                        };
                        lex_hits.push((fid, matched as f64 + pred_bonus));
                    }
                }
                lex_hits.sort_by(|a, b| b.1.total_cmp(&a.1));
                lex_hits.truncate(32);
            }

            // 4. Channel 3: Optional Stage B dense `i8` cosine scan (`source_kind = 'fact'`).
            let mut sem_hits: Vec<(String, f64)> = Vec::new();
            if let Some(dq) = effective_dense {
                let mut sem_stmt = conn.prepare(
                    "SELECT f.fact_id, me.vec_i8
                     FROM memory_embeddings me
                     JOIN memory_facts f
                       ON f.scope = me.scope AND f.fact_id = me.source_key
                     WHERE me.source_kind = 'fact'
                       AND me.scope IN (?1, ?2, ?3)
                       AND me.model_fingerprint = ?4
                       AND f.status != 'REVOKED'",
                )?;
                let rows =
                    sem_stmt.query_map(params![s0, s1, s2, dq.model_fingerprint.as_str()], |r| {
                        Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
                    })?;
                for row in rows {
                    let (fid, blob) = row?;
                    if let Some(cos) = cosine_i8_unit(&blob, &dq.vector)
                        && cos >= dq.min_cosine
                    {
                        sem_hits.push((fid, cos as f64));
                    }
                }
                sem_hits.sort_by(|a, b| b.1.total_cmp(&a.1));
                sem_hits.truncate(24);
            }

            // 5. Merge candidate ranks across all 3 channels via calibrated RRF.
            struct Candidate {
                hop: u8,
                graph_rank: Option<usize>,
                lex_rank: Option<usize>,
                s_lex: f64,
                sem_rank: Option<usize>,
                s_sem: f64,
            }
            let mut cands: HashMap<String, Candidate> = HashMap::new();
            for (idx, (fid, hop)) in graph_hits.into_iter().enumerate() {
                cands
                    .entry(fid)
                    .and_modify(|c| {
                        c.hop = c.hop.min(hop);
                        c.graph_rank = Some(c.graph_rank.map_or(idx + 1, |r| r.min(idx + 1)));
                    })
                    .or_insert(Candidate {
                        hop,
                        graph_rank: Some(idx + 1),
                        lex_rank: None,
                        s_lex: 0.0,
                        sem_rank: None,
                        s_sem: 0.0,
                    });
            }
            for (idx, (fid, lex_raw)) in lex_hits.into_iter().enumerate() {
                let s_lex = (lex_raw / (lex_raw + 3.0)).clamp(0.0, 1.0);
                cands
                    .entry(fid)
                    .and_modify(|c| {
                        c.lex_rank = Some(idx + 1);
                        c.s_lex = s_lex;
                    })
                    .or_insert(Candidate {
                        hop: 0,
                        graph_rank: None,
                        lex_rank: Some(idx + 1),
                        s_lex,
                        sem_rank: None,
                        s_sem: 0.0,
                    });
            }
            let sem_floor = effective_dense.map_or(0.5, |d| d.min_cosine as f64);
            let sem_denom = (1.0 - sem_floor).max(1e-6);
            for (idx, (fid, cos_val)) in sem_hits.into_iter().enumerate() {
                let s_sem = ((cos_val - sem_floor) / sem_denom).clamp(0.0, 1.0);
                cands
                    .entry(fid)
                    .and_modify(|c| {
                        c.sem_rank = Some(idx + 1);
                        c.s_sem = s_sem;
                    })
                    .or_insert(Candidate {
                        hop: 0,
                        graph_rank: None,
                        lex_rank: None,
                        s_lex: 0.0,
                        sem_rank: Some(idx + 1),
                        s_sem,
                    });
            }

            let queried_pred = detect_queried_predicate(query_text);
            let window_after_ms = opts.after_ms.or(match opts.temporal_scope {
                TemporalScope::Recent24h => Some(opts.reference_ts.saturating_sub(DAY_MS)),
                TemporalScope::Recent7d => Some(opts.reference_ts.saturating_sub(7 * DAY_MS)),
                TemporalScope::Current | TemporalScope::Historical => None,
            });
            let window_before_ms = opts.before_ms;

            let mut scored: Vec<RecalledFact> = Vec::new();
            for (fid, cand) in cands {
                let Some(mut fact) = hydrate_fact_row_as_of_in_conn(conn, &fid, opts.as_of_seq)?
                else {
                    continue;
                };
                if fact.status == "REVOKED" {
                    continue;
                }
                // Strict `as_of_seq` historical replay isolation (zero time-travel leakage:
                // filters `memory_fact_evidence` by `event_seq <= seq_cap` and recomputes quorum!).
                if let Some(seq_cap) = opts.as_of_seq {
                    if fact.evidence_seqs.is_empty() {
                        continue;
                    }
                    let prior_quorum_met = fact.is_pinned
                        || fact.has_self_authority
                        || fact.has_trusted_authority
                        || fact.distinct_actors >= 2;
                    if fact.status == "ACTIVE" && !prior_quorum_met {
                        fact.status = "CONTESTED".to_string();
                    } else if fact.status == "SUPERSEDED" {
                        if !prior_quorum_met {
                            fact.status = "CONTESTED".to_string();
                            fact.valid_to_ms = None;
                            fact.superseded_by = None;
                            fact.superseded_by_value = None;
                            fact.superseded_by_valid_from_ms = None;
                        } else if let Some(ref sup_id) = fact.superseded_by {
                            let sup_existed: i64 = conn
                                .query_row(
                                    "SELECT EXISTS(
                                       SELECT 1 FROM memory_fact_evidence
                                       WHERE scope = ?1 AND fact_id = ?2 AND event_seq <= ?3
                                     )",
                                    params![fact.scope, sup_id, seq_cap],
                                    |r| r.get(0),
                                )
                                .unwrap_or(0);
                            if sup_existed == 0 {
                                fact.status = "ACTIVE".to_string();
                                fact.valid_to_ms = None;
                                fact.superseded_by = None;
                                fact.superseded_by_value = None;
                                fact.superseded_by_valid_from_ms = None;
                            }
                        }
                    }
                }
                // Temporal range filter (`after_ms`, `before_ms`, `Recent24h`, `Recent7d`).
                if let Some(after) = window_after_ms {
                    let overlaps_after = fact.valid_from_ms >= after
                        || fact.ingested_at_ms >= after
                        || fact.valid_to_ms.is_none_or(|vto| vto >= after);
                    if !overlaps_after {
                        continue;
                    }
                }
                if let Some(before) = window_before_ms
                    && fact.valid_from_ms > before
                {
                    continue;
                }

                // Under non-historical scopes, include `SUPERSEDED` facts ONLY if `include_historical`
                // is true OR the query explicitly mentions the outdated value (System 0 premise-check!).
                let premise_matched = fact.status == "SUPERSEDED"
                    && fact.object_value.chars().count() >= 2
                    && query_lower.contains(&fact.object_value.to_lowercase());
                if fact.status == "SUPERSEDED"
                    && opts.temporal_scope != TemporalScope::Historical
                    && !opts.include_historical
                    && !premise_matched
                {
                    continue;
                }

                let r_graph = cand.graph_rank.map_or(0.0, |r| {
                    let hop_w = if cand.hop <= 1 { 1.15 } else { 0.85 };
                    hop_w / (60.0 + r as f64)
                });
                let r_lex = cand.lex_rank.map_or(0.0, |r| 1.0 / (60.0 + r as f64));
                let r_sem = cand.sem_rank.map_or(0.0, |r| 1.0 / (60.0 + r as f64));
                let quality_mult = 1.0 + 0.5 * cand.s_lex.max(cand.s_sem);
                let status_mult = match fact.status.as_str() {
                    "ACTIVE" => 1.25,
                    "SUPERSEDED" if premise_matched => 1.15,
                    "SUPERSEDED" => 0.90,
                    _ => 0.80,
                };
                let pred_mult = if queried_pred
                    .is_some_and(|qp| predicate_matches_queried_family(&fact.predicate, qp))
                {
                    1.35
                } else {
                    1.0
                };
                let score =
                    (r_graph + r_lex + r_sem) * quality_mult * status_mult * pred_mult;
                let badge = compute_epistemic_badge(&fact);
                scored.push(RecalledFact {
                    fact,
                    hop: cand.hop,
                    score,
                    badge,
                });
            }

            scored.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| b.fact.valid_from_ms.cmp(&a.fact.valid_from_ms))
            });
            // Authoritative `owner/canonical` precedence & deduplication for verified Owner `private/*` DMs:
            // When Owner updated or contested a `single`-cardinality fact on another platform,
            // `owner/canonical` carries the authoritative `ACTIVE`/`SUPERSEDED`/`CONTESTED` status
            // and MUST override stale local platform `ACTIVE` duplicates (including on premise-check queries!).
            if is_owner_canonical_allowed {
                let owner_tag = format!("@{}", active_scope.id());
                let mut canon_triple_status: HashMap<(String, String, String), String> =
                    HashMap::new();
                let mut canon_single_active: HashMap<(String, String), String> = HashMap::new();
                if let Ok(mut st) = conn.prepare(
                    "SELECT subject_entity, predicate, LOWER(TRIM(object_value)), cardinality, status
                     FROM memory_facts
                     WHERE scope = 'owner/canonical'
                       AND status IN ('ACTIVE', 'SUPERSEDED', 'CONTESTED')",
                ) && let Ok(rows) = st.query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                    ))
                }) {
                    for (subj, pred, val_l, card, status) in rows.flatten() {
                        if card == "single" && status == "ACTIVE" {
                            canon_single_active.insert((subj.clone(), pred.clone()), val_l.clone());
                        }
                        canon_triple_status
                            .entry((subj, pred, val_l))
                            .and_modify(|cur| {
                                if status == "ACTIVE" || (cur != "ACTIVE" && status == "SUPERSEDED")
                                {
                                    *cur = status.clone();
                                }
                            })
                            .or_insert(status);
                    }
                }

                let norm_key = |f: &MemoryFactRow| -> (String, String, String) {
                    let norm_subj = if f.subject_entity == owner_tag {
                        "@owner".to_string()
                    } else {
                        f.subject_entity.clone()
                    };
                    (
                        norm_subj,
                        f.predicate.clone(),
                        f.object_value.trim().to_ascii_lowercase(),
                    )
                };

                // 1. Suppress stale local platform `ACTIVE` rows superseded or contested in `owner/canonical`.
                scored.retain(|r| {
                    if r.fact.scope == "owner/canonical" {
                        return true;
                    }
                    let (norm_subj, pred, val_l) = norm_key(&r.fact);
                    if r.fact.status == "ACTIVE" {
                        if canon_triple_status
                            .get(&(norm_subj.clone(), pred.clone(), val_l.clone()))
                            .is_some_and(|st| st != "ACTIVE")
                        {
                            return false;
                        }
                        if r.fact.cardinality == "single"
                            && canon_single_active
                                .get(&(norm_subj, pred))
                                .is_some_and(|active_val| active_val != &val_l)
                        {
                            return false;
                        }
                    }
                    true
                });

                // 2. On `(norm_subj, predicate, lower_value)` collisions, ALWAYS keep `owner/canonical`
                //    over the local platform duplicate so canonical `SUPERSEDED`/`superseded_by` metadata wins!
                let mut canon_claimed: HashSet<(String, String, String)> = HashSet::new();
                for r in &scored {
                    if r.fact.scope == "owner/canonical" {
                        canon_claimed.insert(norm_key(&r.fact));
                    }
                }
                let mut seen_owner_facts: HashSet<(String, String, String)> = HashSet::new();
                scored.retain(|r| {
                    let key = norm_key(&r.fact);
                    if r.fact.scope != "owner/canonical" && canon_claimed.contains(&key) {
                        return false;
                    }
                    seen_owner_facts.insert(key)
                });
            }
            scored.truncate(opts.limit);

            // Abstention badge: scope to explicitly mentioned query entities when present (so a
            // speaker's own fact never suppresses abstention when asking about someone else), match
            // predicate families (`favorite` <-> `favorite_drink`/`likes`), and count valid
            // `SUPERSEDED` answers on historical/bounded queries (`before_ms` / `Historical` / `include_historical`).
            let is_historical_query = opts.before_ms.is_some()
                || opts.temporal_scope == TemporalScope::Historical
                || opts.include_historical;
            let missing_predicate_hint = queried_pred.and_then(|pred| {
                let has_recorded_answer = scored.iter().any(|r| {
                    let status_ok = r.fact.status == "ACTIVE"
                        || (is_historical_query && r.fact.status == "SUPERSEDED");
                    let target_ok = explicit_query_entities.is_empty()
                        || explicit_query_entities.contains(&r.fact.subject_entity);
                    status_ok && target_ok && predicate_matches_queried_family(&r.fact.predicate, pred)
                });
                if has_recorded_answer {
                    None
                } else {
                    Some(pred.to_string())
                }
            });

            Ok(FactRecallResult {
                temporal_scope: opts.temporal_scope,
                facts: scored,
                missing_predicate_hint,
            })
        })
    }

    /// Lists `ACTIVE` `memory_facts` lacking an up-to-date Stage B embedding for `model_fingerprint`.
    /// Filters `me.source_key IS NULL` directly in SQL BEFORE `LIMIT` so pagination drains the
    /// entire backlog across all scopes without ever starving older facts (#33+).
    pub fn list_unembedded_active_facts(
        &self,
        model_fingerprint: &str,
        limit: usize,
    ) -> Result<Vec<PendingFactEmbed>, MemoryError> {
        let clamped = limit.clamp(1, 64) as i64;
        self.with_read_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT f.scope, f.fact_id, f.subject_entity, f.predicate, f.object_entity, f.object_value
                 FROM memory_facts f
                 LEFT JOIN memory_embeddings me
                   ON me.scope = f.scope
                  AND me.source_kind = 'fact'
                  AND me.source_key = f.fact_id
                  AND me.model_fingerprint = ?1
                 WHERE f.status = 'ACTIVE'
                   AND me.source_key IS NULL
                 ORDER BY f.updated_at DESC, f.fact_id ASC
                 LIMIT ?2",
            )?;
            let mut out = Vec::new();
            let rows = stmt.query_map(params![model_fingerprint, clamped], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, Option<String>>(4)?,
                    r.get::<_, String>(5)?,
                ))
            })?;
            for row in rows {
                let (scope, fact_id, subj, pred, obj_e, obj_v) = row?;
                let sha = fact_content_sha256(&subj, &pred, obj_e.as_deref(), &obj_v);
                out.push(PendingFactEmbed {
                    scope,
                    fact_id,
                    source_sha256: sha,
                    embed_text: format_fact_embed_text(&subj, &pred, obj_e.as_deref(), &obj_v),
                });
            }
            Ok(out)
        })
    }

    /// CAS-guarded write of Stage B quantized `i8` embeddings for `memory_facts`: skips any fact
    /// that was revoked or modified while the embedding HTTP call was in flight.
    pub fn upsert_fact_embeddings_cas(
        &self,
        model_fingerprint: &str,
        items: &[(String, String, String, Vec<u8>)],
        now_ts: i64,
    ) -> Result<usize, MemoryError> {
        if items.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let mut written = 0usize;
        for (scope, fact_id, expected_sha, vec_i8) in items {
            let dims = vec_i8.len();
            if !(64..=1536).contains(&dims) {
                continue;
            }
            let current: Option<(String, String, Option<String>, String, String)> = tx
                .query_row(
                    "SELECT subject_entity, predicate, object_entity, object_value, status
                     FROM memory_facts
                     WHERE scope = ?1 AND fact_id = ?2",
                    params![scope, fact_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                )
                .optional()?;
            let Some((subj, pred, obj_e, obj_v, status)) = current else {
                continue;
            };
            if status != "ACTIVE" {
                continue;
            }
            let live_sha = fact_content_sha256(&subj, &pred, obj_e.as_deref(), &obj_v);
            if !expected_sha.is_empty() && live_sha != *expected_sha {
                continue;
            }
            tx.execute(
                "INSERT INTO memory_embeddings
                   (scope, source_kind, source_key, source_sha256, model_fingerprint, dims, vec_i8, updated_at)
                 VALUES (?1, 'fact', ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(scope, source_kind, source_key) DO UPDATE SET
                   source_sha256 = excluded.source_sha256,
                   model_fingerprint = excluded.model_fingerprint,
                   dims = excluded.dims,
                   vec_i8 = excluded.vec_i8,
                   updated_at = excluded.updated_at",
                params![
                    scope,
                    fact_id,
                    live_sha,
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

    /// Counts `memory_embeddings` rows for `source_kind = 'fact'` in `scope` (for tests & evals).
    pub fn count_fact_embeddings(
        &self,
        scope: &ActiveScope,
        fact_id: Option<&str>,
    ) -> Result<usize, MemoryError> {
        self.with_read_conn(|conn| {
            let cnt: i64 = conn.query_row(
                "SELECT COUNT(*) FROM memory_embeddings
                 WHERE scope = ?1 AND source_kind = 'fact' AND (?2 IS NULL OR source_key = ?2)",
                params![scope.to_key(), fact_id],
                |r| r.get(0),
            )?;
            Ok(cnt.max(0) as usize)
        })
    }
}

fn generate_unique_fact_id(tx: &rusqlite::Transaction<'_>) -> Result<String, rusqlite::Error> {
    for _ in 0..8 {
        let hex = uuid::Uuid::new_v4().simple().to_string();
        let candidate = format!("f-{}", &hex[..8]);
        let exists: i64 = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM memory_facts WHERE fact_id = ?1)",
            params![candidate],
            |r| r.get(0),
        )?;
        if exists == 0 {
            return Ok(candidate);
        }
    }
    Ok(format!("f-{}", uuid::Uuid::new_v4().simple()))
}

fn has_other_pinned_active_single(
    tx: &rusqlite::Transaction<'_>,
    scope_key: &str,
    subject_entity: &str,
    predicate: &str,
    exclude_fact_id: &str,
) -> Result<bool, rusqlite::Error> {
    let exists: i64 = tx.query_row(
        "SELECT EXISTS(
           SELECT 1 FROM memory_facts
           WHERE scope = ?1
             AND subject_entity = ?2
             AND predicate = ?3
             AND cardinality = 'single'
             AND status = 'ACTIVE'
             AND is_pinned = 1
             AND fact_id != ?4
         )",
        params![scope_key, subject_entity, predicate, exclude_fact_id],
        |r| r.get(0),
    )?;
    Ok(exists != 0)
}

struct PromotionOutcome {
    final_status: FactStatus,
    superseded_count: usize,
}

/// Applies bi-temporal promotion invariants for a quorum-verified fact:
/// - `ACTIVE` facts ALWAYS have `valid_to_ms = NULL`.
/// - Closed historical facts (`valid_to_ms.is_some()`) or older `single`-cardinality facts
///   (`valid_from_ms < current_active.valid_from_ms`) are stored as `SUPERSEDED` without clobbering
///   a newer live `ACTIVE` fact.
/// - Pinned `single`-cardinality facts (`is_pinned = 1`) are NEVER auto-superseded.
#[allow(clippy::too_many_arguments)]
fn promote_quorum_verified_fact_in_tx(
    tx: &rusqlite::Transaction<'_>,
    scope_key: &str,
    fact_id: &str,
    subject_entity: &str,
    predicate: &str,
    cardinality: FactCardinality,
    valid_from_ms: i64,
    valid_to_ms: Option<i64>,
    origin_tier_str: &str,
    confidence: f64,
    now_ts: i64,
) -> Result<PromotionOutcome, rusqlite::Error> {
    // 1. Closed historical fact (`valid_to_ms` explicitly set): NEVER becomes `ACTIVE` and NEVER
    //    overwrites a live `ACTIVE` fact.
    if let Some(vto_raw) = valid_to_ms {
        let clamped_vto = vto_raw.max(valid_from_ms);
        let active_sup: Option<String> = if cardinality == FactCardinality::Single {
            tx.query_row(
                "SELECT fact_id FROM memory_facts
                 WHERE scope = ?1 AND subject_entity = ?2 AND predicate = ?3
                   AND cardinality = 'single' AND status = 'ACTIVE' AND fact_id != ?4
                 ORDER BY is_pinned DESC, valid_from_ms DESC LIMIT 1",
                params![scope_key, subject_entity, predicate, fact_id],
                |r| r.get(0),
            )
            .optional()?
        } else {
            None
        };
        tx.execute(
            "UPDATE memory_facts
             SET status = 'SUPERSEDED',
                 valid_to_ms = ?1,
                 superseded_by = ?2,
                 confidence = MAX(confidence, ?3),
                 origin_tier = ?4,
                 updated_at = ?5
             WHERE scope = ?6 AND fact_id = ?7",
            params![
                clamped_vto,
                active_sup,
                confidence,
                origin_tier_str,
                now_ts,
                scope_key,
                fact_id,
            ],
        )?;
        return Ok(PromotionOutcome {
            final_status: FactStatus::Superseded,
            superseded_count: 0,
        });
    }

    if cardinality == FactCardinality::Single {
        if has_other_pinned_active_single(tx, scope_key, subject_entity, predicate, fact_id)? {
            tx.execute(
                "UPDATE memory_facts
                 SET status = 'CONTESTED',
                     valid_to_ms = NULL,
                     confidence = MAX(confidence, ?1),
                     origin_tier = ?2,
                     updated_at = ?3
                 WHERE scope = ?4 AND fact_id = ?5",
                params![confidence, origin_tier_str, now_ts, scope_key, fact_id],
            )?;
            return Ok(PromotionOutcome {
                final_status: FactStatus::Contested,
                superseded_count: 0,
            });
        }
        // Out-of-order chronological guard: if a strictly NEWER live ACTIVE single fact already
        // exists (`f_cur.valid_from_ms > valid_from_ms`), record this older fact as `SUPERSEDED`
        // linked to `f_cur` rather than overwriting the newer live state!
        let newer_active: Option<(String, i64)> = tx
            .query_row(
                "SELECT fact_id, valid_from_ms
                 FROM memory_facts
                 WHERE scope = ?1
                   AND subject_entity = ?2
                   AND predicate = ?3
                   AND cardinality = 'single'
                   AND status = 'ACTIVE'
                   AND fact_id != ?4
                   AND valid_from_ms > ?5
                 ORDER BY valid_from_ms DESC
                 LIMIT 1",
                params![scope_key, subject_entity, predicate, fact_id, valid_from_ms],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        if let Some((cur_id, cur_vf)) = newer_active {
            tx.execute(
                "UPDATE memory_facts
                 SET status = 'SUPERSEDED',
                     superseded_by = ?1,
                     valid_to_ms = ?2,
                     confidence = MAX(confidence, ?3),
                     origin_tier = ?4,
                     updated_at = ?5
                 WHERE scope = ?6 AND fact_id = ?7",
                params![
                    cur_id,
                    cur_vf,
                    confidence,
                    origin_tier_str,
                    now_ts,
                    scope_key,
                    fact_id,
                ],
            )?;
            return Ok(PromotionOutcome {
                final_status: FactStatus::Superseded,
                superseded_count: 0,
            });
        }
    }

    // Current active state: `valid_to_ms` MUST be NULL.
    tx.execute(
        "UPDATE memory_facts
         SET status = 'ACTIVE',
             valid_to_ms = NULL,
             superseded_by = NULL,
             confidence = MAX(confidence, ?1),
             origin_tier = ?2,
             updated_at = ?3
         WHERE scope = ?4 AND fact_id = ?5",
        params![confidence, origin_tier_str, now_ts, scope_key, fact_id],
    )?;
    let sup = if cardinality == FactCardinality::Single {
        supersede_other_active_singles(
            tx,
            scope_key,
            subject_entity,
            predicate,
            fact_id,
            valid_from_ms,
            now_ts,
        )?
    } else {
        0
    };
    Ok(PromotionOutcome {
        final_status: FactStatus::Active,
        superseded_count: sup,
    })
}

fn predicate_matches_queried_family(fact_pred: &str, queried_pred: &str) -> bool {
    if fact_pred == queried_pred {
        return true;
    }
    match queried_pred {
        "favorite" => {
            fact_pred.starts_with("favorite_")
                || fact_pred.starts_with("favourite_")
                || matches!(fact_pred, "favourite" | "likes" | "prefers")
        }
        "lives_in" => matches!(
            fact_pred,
            "city" | "location" | "residence" | "moved_to" | "based_in"
        ),
        "allergic_to" => matches!(fact_pred, "allergy" | "dietary_restriction" | "cannot_eat"),
        "works_at" => matches!(
            fact_pred,
            "job" | "occupation" | "company" | "role" | "employer"
        ),
        "has_pet" => matches!(fact_pred, "pet" | "owns_pet"),
        "birthday" => matches!(fact_pred, "birth_date" | "born_on"),
        "timezone" => matches!(fact_pred, "time_zone" | "tz"),
        _ => fact_pred.starts_with(queried_pred),
    }
}

fn supersede_other_active_singles(
    tx: &rusqlite::Transaction<'_>,
    scope_key: &str,
    subject_entity: &str,
    predicate: &str,
    winner_fact_id: &str,
    winner_valid_from_ms: i64,
    now_ts: i64,
) -> Result<usize, rusqlite::Error> {
    let changed = tx.execute(
        "UPDATE memory_facts
         SET status = 'SUPERSEDED',
             superseded_by = ?1,
             valid_to_ms = MAX(valid_from_ms, ?2),
             updated_at = ?3
         WHERE scope = ?4
           AND subject_entity = ?5
           AND predicate = ?6
           AND cardinality = 'single'
           AND status = 'ACTIVE'
           AND is_pinned = 0
           AND fact_id != ?1",
        params![
            winner_fact_id,
            winner_valid_from_ms,
            now_ts,
            scope_key,
            subject_entity,
            predicate,
        ],
    )?;
    Ok(changed)
}

fn alias_matches_query(query_lower: &str, alias_norm: &str) -> bool {
    if alias_norm.chars().count() < 2 {
        return false;
    }
    if !alias_norm.is_ascii() {
        return query_lower.contains(alias_norm);
    }
    let bytes = query_lower.as_bytes();
    let needle = alias_norm.as_bytes();
    let mut start = 0usize;
    while let Some(pos) = query_lower[start..].find(alias_norm) {
        let abs_start = start + pos;
        let abs_end = abs_start + needle.len();
        let left_ok = abs_start == 0 || !bytes[abs_start - 1].is_ascii_alphanumeric();
        let right_ok = abs_end >= bytes.len() || !bytes[abs_end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs_start + 1;
    }
    false
}

fn extract_fact_query_terms(raw: &str, segmented: &str) -> Vec<String> {
    let mut terms: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for src in [segmented, raw] {
        for tok in src.split(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '@'))) {
            if terms.len() >= 20 {
                break;
            }
            let clean = tok.trim().trim_start_matches('@').to_lowercase();
            if clean.is_empty() || (clean.is_ascii() && clean.len() == 1) {
                continue;
            }
            if seen.insert(clean.clone()) {
                terms.push(clean);
            }
        }
    }
    terms
}
