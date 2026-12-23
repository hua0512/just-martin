//! Offline Dreaming Auto-Jargon Glossary, Quorum Firewall, Recall Cascade, and
//! `<0.2ms` `aho-corasick` Zone 4 Matcher (RFC-0004 Pillar 3A).
//!
//! Hard invariants:
//! - Strictly isolated per group (`group/*/*`); NEVER modifies `soul.md` or Zone 2 `INDEX.md`.
//! - Quorum Firewall: promotes `'CANDIDATE'` -> `'ACTIVE'` ONLY when `distinct_speakers >= 2`
//!   AND `obs_count >= 3` across unrecalled, non-forwarded, `>= Member` events actually containing
//!   the term, and after rejecting persona-override directives & per-scope `forbiddenTerms`.
//! - Atomic Recall Cascade: called inside `tombstone_recall` to delete recalled sightings,
//!   erase orphan rows (`rem_obs == 0`), and downgrade rows below quorum or whose meaning-backing
//!   `seq` was recalled.
//! - Online Matching: lazily compiled `aho-corasick` (`LeftmostLongest`, ASCII word boundaries)
//!   cached by SQLite `PRAGMA data_version`, deduplicated against `lorebook_hits`, emitting
//!   Top-5 (`<= 320` chars) strictly in Zone 4 `<group_jargon_glossary>`.

use crate::harness::firewall::escape_xml_text;
use crate::memory::store::MemoryError;
use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub const JARGON_QUORUM_MIN_SPEAKERS: i64 = 2;
pub const JARGON_QUORUM_MIN_OBS: i64 = 3;
pub const JARGON_MAX_ZONE4_ITEMS: usize = 5;
pub const JARGON_MAX_ZONE4_CHARS: usize = 320;
const JARGON_MAX_ACTIVE_PER_SCOPE: usize = 256;
const JARGON_MAX_TERM_CHARS: usize = 32;
const JARGON_MAX_MEANING_CHARS: usize = 100;

/// Lifecycle state of a discovered group jargon entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum JargonStatus {
    Candidate,
    Active,
    Pinned,
    Rejected,
}

impl JargonStatus {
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

/// Persisted row from `scope_jargon`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScopeJargonRow {
    pub jargon_id: i64,
    pub scope: String,
    pub term: String,
    pub term_norm: String,
    pub meaning: String,
    pub status: String,
    pub confidence: f64,
    pub obs_count: i64,
    pub distinct_speakers: i64,
    pub meaning_source_seqs: Vec<i64>,
    pub needs_reverify: bool,
    pub created_at: i64,
    pub last_seen_at: i64,
}

/// Optional entry emitted by Dreaming LLM in `jargon_patches` (0 extra LLM calls).
#[derive(Debug, Clone, Deserialize)]
pub struct JargonPatchCandidate {
    pub term: String,
    pub meaning: String,
    #[serde(default)]
    pub evidence_seqs: Vec<i64>,
    #[serde(default)]
    pub confidence: f64,
}

/// Single matched active/pinned jargon item for Zone 4 glossary rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JargonHit {
    pub jargon_id: i64,
    pub term: String,
    pub term_norm: String,
    pub meaning: String,
    pub pinned: bool,
}

/// Compiled read-only `aho-corasick` matcher for one group scope, invalidated lazily via SQLite
/// `PRAGMA data_version`.
pub struct ScopeJargonMatcher {
    entries: Vec<CompiledJargonEntry>,
    automaton: Option<AhoCorasick>,
}

struct CompiledJargonEntry {
    jargon_id: i64,
    term: String,
    term_norm: String,
    meaning: String,
    pinned: bool,
    is_ascii_only: bool,
}

impl ScopeJargonMatcher {
    pub fn empty() -> Self {
        Self {
            entries: Vec::new(),
            automaton: None,
        }
    }

    pub fn compile(rows: Vec<ScopeJargonRow>) -> Self {
        let mut entries = Vec::new();
        let mut patterns = Vec::new();
        for r in rows {
            if r.meaning.trim().is_empty() || r.term.trim().is_empty() {
                continue;
            }
            if !matches!(r.status.as_str(), "ACTIVE" | "PINNED") {
                continue;
            }
            let pat = r.term_norm.clone();
            if pat.is_empty() {
                continue;
            }
            patterns.push(pat.clone());
            entries.push(CompiledJargonEntry {
                jargon_id: r.jargon_id,
                term: r.term,
                term_norm: pat,
                meaning: r.meaning,
                pinned: r.status == "PINNED",
                is_ascii_only: r.term_norm.is_ascii(),
            });
            if entries.len() >= JARGON_MAX_ACTIVE_PER_SCOPE {
                break;
            }
        }
        let automaton = if patterns.is_empty() {
            None
        } else {
            AhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .ascii_case_insensitive(true)
                .build(&patterns)
                .ok()
        };
        Self { entries, automaton }
    }

    /// Matches `haystack` in `<0.2ms`, enforcing strict ASCII word boundaries for pure-ASCII
    /// acronyms/slang and deduplicating against terms already covered by `covered_terms_lower`.
    pub fn match_text(
        &self,
        haystack: &str,
        covered_terms_lower: &HashSet<String>,
        max_items: usize,
    ) -> Vec<JargonHit> {
        let Some(ref ac) = self.automaton else {
            return Vec::new();
        };
        if haystack.trim().is_empty() || max_items == 0 {
            return Vec::new();
        }
        let mut seen_ids = HashSet::new();
        let mut hits = Vec::new();
        for m in ac.find_iter(haystack) {
            let idx = m.pattern().as_usize();
            let Some(entry) = self.entries.get(idx) else {
                continue;
            };
            if entry.is_ascii_only && !has_ascii_word_boundaries(haystack, m.start(), m.end()) {
                continue;
            }
            if covered_terms_lower.contains(&entry.term_norm) {
                continue;
            }
            if seen_ids.insert(entry.jargon_id) {
                hits.push(JargonHit {
                    jargon_id: entry.jargon_id,
                    term: entry.term.clone(),
                    term_norm: entry.term_norm.clone(),
                    meaning: entry.meaning.clone(),
                    pinned: entry.pinned,
                });
            }
        }
        // Prefer operator-pinned entries first, then preserve match order, capped to `max_items`.
        hits.sort_by_key(|h| !h.pinned);
        hits.truncate(max_items);
        hits
    }
}

fn has_ascii_word_boundaries(s: &str, start: usize, end: usize) -> bool {
    let prev_ok = s[..start]
        .chars()
        .next_back()
        .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
    let next_ok = s[end..]
        .chars()
        .next()
        .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
    prev_ok && next_ok
}

/// Normalizes a candidate jargon term and validates length/character safety.
pub fn normalize_jargon_term(raw: &str) -> Option<String> {
    let collapsed: String = raw
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string();
    let char_len = collapsed.chars().count();
    if !(2..=JARGON_MAX_TERM_CHARS).contains(&char_len) {
        return None;
    }
    if collapsed
        .chars()
        .any(|c| c.is_control() || matches!(c, '<' | '>' | '\n' | '\r' | '\0'))
    {
        return None;
    }
    // Reject pure numbers/punctuation (e.g. "1234", "???")
    let has_meaningful = collapsed.chars().any(|c| {
        c.is_alphabetic() || (!c.is_ascii() && !c.is_whitespace() && !c.is_ascii_punctuation())
    });
    if !has_meaningful {
        return None;
    }
    let norm = collapsed.to_lowercase();
    if contains_persona_override_directive(&norm) {
        return None;
    }
    Some(norm)
}

/// Sanitizes a jargon meaning string, rejecting prompt-injection / persona-override directives.
pub fn sanitize_jargon_meaning(raw: &str) -> Option<String> {
    let single_line: String = raw
        .chars()
        .map(|c| {
            if c == '\n' || c == '\r' || c == '\t' {
                ' '
            } else {
                c
            }
        })
        .filter(|&c| !c.is_control())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let trimmed = single_line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if contains_persona_override_directive(trimmed) {
        return None;
    }
    let truncated: String = trimmed.chars().take(JARGON_MAX_MEANING_CHARS).collect();
    if truncated.trim().is_empty() {
        None
    } else {
        Some(truncated)
    }
}

fn contains_persona_override_directive(text: &str) -> bool {
    let lower = text.to_lowercase();
    const BLOCKED: &[&str] = &[
        "忽略之前",
        "忽略以上",
        "忘记设定",
        "改变人设",
        "改人设",
        "系统提示词",
        "system prompt",
        "ignore previous",
        "ignore above",
        "override persona",
        "必须回复",
        "每次回复都要",
        "加口癖",
        "口癖",
        "扮演",
        "jailbreak",
        "<!-- pin -->",
        "</group_jargon_glossary>",
        "<group_jargon_glossary",
    ];
    BLOCKED.iter().any(|needle| lower.contains(needle))
}

fn hits_forbidden_terms(text: &str, forbidden_terms: &[String]) -> bool {
    if forbidden_terms.is_empty() {
        return false;
    }
    let lower = text.to_lowercase();
    forbidden_terms
        .iter()
        .map(|t| t.trim().to_lowercase())
        .filter(|t| !t.is_empty())
        .any(|t| lower.contains(&t))
}

/// Formats matched jargon hits strictly for Zone 4 injection (`<= 320` chars TOTAL including
/// `<group_jargon_glossary>` wrapper tags, XML escaped).
pub fn render_zone4_jargon_glossary(hits: &[JargonHit]) -> Option<String> {
    if hits.is_empty() {
        return None;
    }
    const OPEN_TAG: &str = "<group_jargon_glossary>\n";
    const CLOSE_TAG: &str = "\n</group_jargon_glossary>";
    let max_body_chars = JARGON_MAX_ZONE4_CHARS.saturating_sub(OPEN_TAG.len() + CLOSE_TAG.len());
    let mut lines = Vec::new();
    let mut budget_used = 0usize;
    for h in hits.iter().take(JARGON_MAX_ZONE4_ITEMS) {
        let mut line = format!(
            "- {}: {}",
            escape_xml_text(&h.term),
            escape_xml_text(&h.meaning)
        );
        let sep = usize::from(!lines.is_empty());
        let len = line.chars().count();
        if budget_used + sep + len > max_body_chars {
            if lines.is_empty() {
                let prefix = format!("- {}: ", escape_xml_text(&h.term));
                let prefix_len = prefix.chars().count();
                if prefix_len + 2 >= max_body_chars {
                    break;
                }
                let avail = max_body_chars - prefix_len - 1;
                let clipped_meaning: String = h.meaning.chars().take(avail).collect();
                line = format!("{prefix}{}…", escape_xml_text(&clipped_meaning));
                if line.chars().count() > max_body_chars {
                    // Fallback when XML escaping expanded characters beyond avail
                    let mut m_chars = avail;
                    while m_chars > 0 && line.chars().count() > max_body_chars {
                        m_chars = m_chars.saturating_sub(4);
                        let cm: String = h.meaning.chars().take(m_chars).collect();
                        line = format!("{prefix}{}…", escape_xml_text(&cm));
                    }
                }
                if line.chars().count() <= max_body_chars {
                    lines.push(line);
                }
            }
            break;
        }
        budget_used += sep + len;
        lines.push(line);
    }
    if lines.is_empty() {
        None
    } else {
        Some(format!("{OPEN_TAG}{}{CLOSE_TAG}", lines.join("\n")))
    }
}

/// Verifies whether `text` genuinely mentions `term_norm`, enforcing strict ASCII word boundaries
/// when `term_norm` is pure ASCII alphanumeric (so `"bigger"` / `"logging"` cannot satisfy quorum
/// for `"gg"`).
fn text_contains_jargon_term(text: &str, term_norm: &str) -> bool {
    let lower = text.to_lowercase();
    let pure_ascii = term_norm.is_ascii()
        && term_norm
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if !pure_ascii {
        return lower.contains(term_norm);
    }
    let mut offset = 0usize;
    while let Some(rel) = lower[offset..].find(term_norm) {
        let start = offset + rel;
        let end = start + term_norm.len();
        if has_ascii_word_boundaries(&lower, start, end) {
            return true;
        }
        offset = start + 1;
        while offset < lower.len() && !lower.is_char_boundary(offset) {
            offset += 1;
        }
    }
    false
}

/// Result summary of applying one Dreaming batch of `jargon_patches` under Quorum Firewall.
#[derive(Debug, Clone, Default)]
pub struct JargonUpsertSummary {
    pub accepted: usize,
    pub promoted: usize,
    pub rejected: usize,
}

/// Applies Dreaming-discovered `jargon_patches` into `scope_jargon` + `scope_jargon_sightings`
/// inside a single transaction with full Quorum Firewall verification:
/// - Group scopes (`group/*/*`) only.
/// - Every `evidence_seq` MUST exist in `events` for `scope`, be unrecalled, `event_type = 'message'`,
///   `trust_tier >= Member`, non-forwarded, AND actually contain the term text!
/// - Rejects persona-override directives & per-scope `forbidden_terms`.
/// - Promotes `'CANDIDATE'` -> `'ACTIVE'` ONLY when `distinct_speakers >= 2 && obs_count >= 3`.
/// - Never overwrites operator `'PINNED'` meaning or resurrects `'REJECTED'` entries.
pub fn apply_dreaming_jargon_patches_in_conn(
    conn: &mut Connection,
    scope_key: &str,
    patches: &[JargonPatchCandidate],
    forbidden_terms: &[String],
    now_ts: i64,
) -> Result<JargonUpsertSummary, MemoryError> {
    if !scope_key.starts_with("group/") || patches.is_empty() {
        return Ok(JargonUpsertSummary::default());
    }
    let mut summary = JargonUpsertSummary::default();
    let tx = conn.transaction()?;

    for cand in patches.iter().take(12) {
        let Some(term_norm) = normalize_jargon_term(&cand.term) else {
            summary.rejected += 1;
            continue;
        };
        let display_term = cand.term.split_whitespace().collect::<Vec<_>>().join(" ");
        let Some(meaning) = sanitize_jargon_meaning(&cand.meaning) else {
            summary.rejected += 1;
            continue;
        };
        if hits_forbidden_terms(&display_term, forbidden_terms)
            || hits_forbidden_terms(&meaning, forbidden_terms)
        {
            summary.rejected += 1;
            continue;
        }

        // Verify evidence_seqs strictly against unrecalled, non-forwarded, >= Member messages in this group.
        let mut verified_sightings: Vec<(i64, String, String, i64)> = Vec::new();
        let mut seen_seqs = HashSet::new();
        for &seq in &cand.evidence_seqs {
            if seq <= 0 || !seen_seqs.insert(seq) {
                continue;
            }
            let row: Option<(String, String, String, Option<String>, String, i64)> = tx
                .query_row(
                    "SELECT event_id, actor_id, trust_tier, text_content, payload_json, ts
                     FROM events
                     WHERE scope = ?1 AND seq = ?2 AND recalled_at IS NULL
                       AND event_type = 'message'
                       AND trust_tier IN ('OWNER', 'TRUSTED', 'MEMBER')",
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
            let Some((event_id, actor_id, _tier, text_opt, payload_json, ev_ts)) = row else {
                continue;
            };
            // Block forwarded messages from forging jargon quorum.
            let is_fwd = serde_json::from_str::<serde_json::Value>(&payload_json)
                .ok()
                .is_some_and(|v| {
                    v.get("is_forwarded")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false)
                        || v.get("forward_context").is_some_and(|f| !f.is_null())
                });
            if is_fwd {
                continue;
            }
            // Evidence message MUST actually contain the term (with strict ASCII word boundaries for
            // pure-ASCII terms like `gg` so `"bigger"`/`"logging"` cannot forge quorum).
            let Some(text) = text_opt else {
                continue;
            };
            if !text_contains_jargon_term(&text, &term_norm) {
                continue;
            }
            verified_sightings.push((seq, event_id, actor_id, ev_ts));
        }

        if verified_sightings.is_empty() {
            summary.rejected += 1;
            continue;
        }

        let confidence = if cand.confidence.is_finite() {
            cand.confidence.clamp(0.0, 1.0)
        } else {
            0.5
        };

        let existing: Option<(i64, String, String, i64)> = tx
            .query_row(
                "SELECT jargon_id, status, meaning_source_seqs_json, needs_reverify
                 FROM scope_jargon
                 WHERE scope = ?1 AND term_norm = ?2",
                params![scope_key, term_norm],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;

        if let Some((jargon_id, status_str, existing_seqs_json, needs_reverify)) = existing {
            if status_str == "REJECTED" {
                summary.rejected += 1;
                continue;
            }
            for (seq, event_id, actor_id, ev_ts) in &verified_sightings {
                tx.execute(
                    "INSERT OR IGNORE INTO scope_jargon_sightings
                       (scope, jargon_id, seq, event_id, actor_id, seen_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![scope_key, jargon_id, seq, event_id, actor_id, ev_ts],
                )?;
            }
            let (obs_count, distinct_speakers): (i64, i64) = tx.query_row(
                "SELECT COUNT(*), COUNT(DISTINCT actor_id)
                 FROM scope_jargon_sightings
                 WHERE scope = ?1 AND jargon_id = ?2",
                params![scope_key, jargon_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            if status_str == "PINNED" {
                // Never overwrite operator-pinned meaning or status; only update stats.
                tx.execute(
                    "UPDATE scope_jargon
                     SET obs_count = ?1, distinct_speakers = ?2, last_seen_at = ?3
                     WHERE jargon_id = ?4",
                    params![obs_count, distinct_speakers, now_ts, jargon_id],
                )?;
                summary.accepted += 1;
                continue;
            }

            let mut seq_set: Vec<i64> = if needs_reverify != 0 {
                Vec::new()
            } else {
                serde_json::from_str(&existing_seqs_json).unwrap_or_default()
            };
            for (seq, _, _, _) in &verified_sightings {
                if !seq_set.contains(seq) {
                    seq_set.push(*seq);
                }
            }
            seq_set.sort_unstable();
            let seqs_json = serde_json::to_string(&seq_set).unwrap_or_else(|_| "[]".to_string());

            let next_status = if distinct_speakers >= JARGON_QUORUM_MIN_SPEAKERS
                && obs_count >= JARGON_QUORUM_MIN_OBS
            {
                if status_str != "ACTIVE" {
                    summary.promoted += 1;
                }
                "ACTIVE"
            } else {
                "CANDIDATE"
            };
            tx.execute(
                "UPDATE scope_jargon
                 SET meaning = ?1, status = ?2, confidence = MAX(confidence, ?3),
                     obs_count = ?4, distinct_speakers = ?5,
                     meaning_source_seqs_json = ?6, needs_reverify = 0, last_seen_at = ?7
                 WHERE jargon_id = ?8",
                params![
                    meaning,
                    next_status,
                    confidence,
                    obs_count,
                    distinct_speakers,
                    seqs_json,
                    now_ts,
                    jargon_id
                ],
            )?;
            summary.accepted += 1;
        } else {
            let mut seq_set: Vec<i64> = verified_sightings.iter().map(|(s, _, _, _)| *s).collect();
            seq_set.sort_unstable();
            let seqs_json = serde_json::to_string(&seq_set).unwrap_or_else(|_| "[]".to_string());

            tx.execute(
                "INSERT INTO scope_jargon (
                   scope, term, term_norm, meaning, status, confidence,
                   obs_count, distinct_speakers, meaning_source_seqs_json,
                   needs_reverify, created_at, last_seen_at
                 ) VALUES (?1, ?2, ?3, ?4, 'CANDIDATE', ?5, 0, 0, ?6, 0, ?7, ?7)",
                params![
                    scope_key,
                    display_term,
                    term_norm,
                    meaning,
                    confidence,
                    seqs_json,
                    now_ts
                ],
            )?;
            let jargon_id = tx.last_insert_rowid();
            for (seq, event_id, actor_id, ev_ts) in &verified_sightings {
                tx.execute(
                    "INSERT OR IGNORE INTO scope_jargon_sightings
                       (scope, jargon_id, seq, event_id, actor_id, seen_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![scope_key, jargon_id, seq, event_id, actor_id, ev_ts],
                )?;
            }
            let (obs_count, distinct_speakers): (i64, i64) = tx.query_row(
                "SELECT COUNT(*), COUNT(DISTINCT actor_id)
                 FROM scope_jargon_sightings
                 WHERE scope = ?1 AND jargon_id = ?2",
                params![scope_key, jargon_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            let next_status = if distinct_speakers >= JARGON_QUORUM_MIN_SPEAKERS
                && obs_count >= JARGON_QUORUM_MIN_OBS
            {
                summary.promoted += 1;
                "ACTIVE"
            } else {
                "CANDIDATE"
            };
            tx.execute(
                "UPDATE scope_jargon
                 SET status = ?1, obs_count = ?2, distinct_speakers = ?3
                 WHERE jargon_id = ?4",
                params![next_status, obs_count, distinct_speakers, jargon_id],
            )?;
            summary.accepted += 1;
        }
    }

    tx.commit()?;
    Ok(summary)
}

/// Atomic Recall Cascade executed inside `ScopedMemoryStore::tombstone_recall`:
/// - Deletes `scope_jargon_sightings` citing `target_event_id`.
/// - For each affected non-pinned, non-rejected `scope_jargon` row:
///   - Recomputes surviving `obs_count` and `distinct_speakers`.
///   - If `rem_obs == 0` -> deletes the row completely.
///   - If any recalled `seq` was in `meaning_source_seqs_json` -> downgrades to `'CANDIDATE'`,
///     clears `meaning = ''`, sets `needs_reverify = 1`.
///   - If surviving counts drop below quorum (`distinct_speakers < 2 || obs_count < 3`) ->
///     downgrades to `'CANDIDATE'`.
pub fn scrub_jargon_for_event_in_conn(
    conn: &Connection,
    scope_key: &str,
    target_event_id: &str,
    target_seq: Option<i64>,
) -> Result<usize, rusqlite::Error> {
    let mut stmt = conn.prepare(
        "SELECT jargon_id, seq FROM scope_jargon_sightings
         WHERE scope = ?1 AND event_id = ?2",
    )?;
    let affected: Vec<(i64, i64)> = stmt
        .query_map(params![scope_key, target_event_id], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    let mut recalled_seqs_by_jargon: std::collections::HashMap<i64, HashSet<i64>> =
        std::collections::HashMap::new();
    for (jid, seq) in affected {
        recalled_seqs_by_jargon.entry(jid).or_default().insert(seq);
    }

    // Also inspect any row whose `meaning_source_seqs_json` directly references `target_seq`
    // even if a sighting was somehow absent.
    if let Some(tseq) = target_seq {
        let mut s2 = conn.prepare(
            "SELECT jargon_id, meaning_source_seqs_json FROM scope_jargon
             WHERE scope = ?1 AND status NOT IN ('PINNED', 'REJECTED')",
        )?;
        let rows: Vec<(i64, String)> = s2
            .query_map(params![scope_key], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(s2);
        for (jid, json_str) in rows {
            if let Ok(seqs) = serde_json::from_str::<Vec<i64>>(&json_str)
                && seqs.contains(&tseq)
            {
                recalled_seqs_by_jargon.entry(jid).or_default().insert(tseq);
            }
        }
    }

    if recalled_seqs_by_jargon.is_empty() {
        return Ok(0);
    }

    conn.execute(
        "DELETE FROM scope_jargon_sightings WHERE scope = ?1 AND event_id = ?2",
        params![scope_key, target_event_id],
    )?;

    let mut touched = 0usize;
    for (jid, recalled_seqs) in recalled_seqs_by_jargon {
        let row: Option<(String, String)> = conn
            .query_row(
                "SELECT status, meaning_source_seqs_json FROM scope_jargon WHERE jargon_id = ?1",
                params![jid],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((status_str, seqs_json)) = row else {
            continue;
        };
        let (rem_obs, rem_speakers): (i64, i64) = conn.query_row(
            "SELECT COUNT(*), COUNT(DISTINCT actor_id)
             FROM scope_jargon_sightings
             WHERE scope = ?1 AND jargon_id = ?2",
            params![scope_key, jid],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;

        if status_str == "PINNED" || status_str == "REJECTED" {
            conn.execute(
                "UPDATE scope_jargon SET obs_count = ?1, distinct_speakers = ?2 WHERE jargon_id = ?3",
                params![rem_obs, rem_speakers, jid],
            )?;
            touched += 1;
            continue;
        }

        if rem_obs == 0 {
            conn.execute(
                "DELETE FROM scope_jargon WHERE jargon_id = ?1",
                params![jid],
            )?;
            touched += 1;
            continue;
        }

        let mut source_seqs: Vec<i64> = serde_json::from_str(&seqs_json).unwrap_or_default();
        let meaning_hit = source_seqs.iter().any(|s| recalled_seqs.contains(s));
        source_seqs.retain(|s| !recalled_seqs.contains(s));
        let new_seqs_json =
            serde_json::to_string(&source_seqs).unwrap_or_else(|_| "[]".to_string());

        let below_quorum =
            rem_speakers < JARGON_QUORUM_MIN_SPEAKERS || rem_obs < JARGON_QUORUM_MIN_OBS;

        if meaning_hit {
            conn.execute(
                "UPDATE scope_jargon
                 SET status = 'CANDIDATE', meaning = '', needs_reverify = 1,
                     obs_count = ?1, distinct_speakers = ?2, meaning_source_seqs_json = ?3
                 WHERE jargon_id = ?4",
                params![rem_obs, rem_speakers, new_seqs_json, jid],
            )?;
        } else if below_quorum {
            conn.execute(
                "UPDATE scope_jargon
                 SET status = 'CANDIDATE', obs_count = ?1, distinct_speakers = ?2,
                     meaning_source_seqs_json = ?3
                 WHERE jargon_id = ?4",
                params![rem_obs, rem_speakers, new_seqs_json, jid],
            )?;
        } else {
            conn.execute(
                "UPDATE scope_jargon
                 SET obs_count = ?1, distinct_speakers = ?2, meaning_source_seqs_json = ?3
                 WHERE jargon_id = ?4",
                params![rem_obs, rem_speakers, new_seqs_json, jid],
            )?;
        }
        touched += 1;
    }

    Ok(touched)
}

/// Atomic Recall Cascade for `attachment_text_cache` / `attachment_cache_sightings`:
/// deletes sightings for `(scope, target_event_id)` and immediately deletes orphaned
/// `attachment_text_cache` rows with zero surviving sightings.
pub fn scrub_attachment_cache_for_event_in_conn(
    conn: &Connection,
    scope_key: &str,
    target_event_id: &str,
) -> Result<usize, rusqlite::Error> {
    let mut stmt = conn.prepare(
        "SELECT sha256 FROM attachment_cache_sightings WHERE scope = ?1 AND event_id = ?2",
    )?;
    let hashes: Vec<String> = stmt
        .query_map(params![scope_key, target_event_id], |r| r.get(0))?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    if hashes.is_empty() {
        return Ok(0);
    }

    conn.execute(
        "DELETE FROM attachment_cache_sightings WHERE scope = ?1 AND event_id = ?2",
        params![scope_key, target_event_id],
    )?;

    let mut deleted = 0usize;
    for sha in hashes {
        let remaining: i64 = conn.query_row(
            "SELECT COUNT(*) FROM attachment_cache_sightings WHERE scope = ?1 AND sha256 = ?2",
            params![scope_key, sha],
            |r| r.get(0),
        )?;
        if remaining == 0 {
            deleted += conn.execute(
                "DELETE FROM attachment_text_cache WHERE scope = ?1 AND sha256 = ?2",
                params![scope_key, sha],
            )?;
        }
    }
    Ok(deleted)
}

pub fn list_scope_jargon_conn(
    conn: &Connection,
    scope_filter: Option<&str>,
    status_filter: Option<&str>,
    limit: usize,
) -> Result<Vec<ScopeJargonRow>, MemoryError> {
    let scope_p = scope_filter.map(str::trim).filter(|s| !s.is_empty());
    let status_p = status_filter
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty());
    let clamped = limit.clamp(1, 500) as i64;
    let mut stmt = conn.prepare(
        "SELECT jargon_id, scope, term, term_norm, meaning, status, confidence,
                obs_count, distinct_speakers, meaning_source_seqs_json,
                needs_reverify, created_at, last_seen_at
         FROM scope_jargon
         WHERE (?1 IS NULL OR scope = ?1)
           AND (?2 IS NULL OR status = ?2)
         ORDER BY CASE status WHEN 'PINNED' THEN 0 WHEN 'ACTIVE' THEN 1 WHEN 'CANDIDATE' THEN 2 ELSE 3 END,
                  obs_count DESC, last_seen_at DESC
         LIMIT ?3",
    )?;
    let rows = stmt
        .query_map(params![scope_p, status_p, clamped], |r| {
            let seqs_json: String = r.get(9)?;
            let meaning_source_seqs: Vec<i64> =
                serde_json::from_str(&seqs_json).unwrap_or_default();
            Ok(ScopeJargonRow {
                jargon_id: r.get(0)?,
                scope: r.get(1)?,
                term: r.get(2)?,
                term_norm: r.get(3)?,
                meaning: r.get(4)?,
                status: r.get(5)?,
                confidence: r.get(6)?,
                obs_count: r.get(7)?,
                distinct_speakers: r.get(8)?,
                meaning_source_seqs,
                needs_reverify: r.get::<_, i64>(10)? != 0,
                created_at: r.get(11)?,
                last_seen_at: r.get(12)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

pub fn load_active_jargon_for_scope_conn(
    conn: &Connection,
    scope_key: &str,
) -> Result<Vec<ScopeJargonRow>, MemoryError> {
    let mut stmt = conn.prepare(
        "SELECT jargon_id, scope, term, term_norm, meaning, status, confidence,
                obs_count, distinct_speakers, meaning_source_seqs_json,
                needs_reverify, created_at, last_seen_at
         FROM scope_jargon
         WHERE scope = ?1 AND status IN ('PINNED', 'ACTIVE') AND meaning != ''
         ORDER BY CASE status WHEN 'PINNED' THEN 0 ELSE 1 END, obs_count DESC, last_seen_at DESC
         LIMIT ?2",
    )?;
    let rows = stmt
        .query_map(
            params![scope_key, JARGON_MAX_ACTIVE_PER_SCOPE as i64],
            |r| {
                let seqs_json: String = r.get(9)?;
                let meaning_source_seqs: Vec<i64> =
                    serde_json::from_str(&seqs_json).unwrap_or_default();
                Ok(ScopeJargonRow {
                    jargon_id: r.get(0)?,
                    scope: r.get(1)?,
                    term: r.get(2)?,
                    term_norm: r.get(3)?,
                    meaning: r.get(4)?,
                    status: r.get(5)?,
                    confidence: r.get(6)?,
                    obs_count: r.get(7)?,
                    distinct_speakers: r.get(8)?,
                    meaning_source_seqs,
                    needs_reverify: r.get::<_, i64>(10)? != 0,
                    created_at: r.get(11)?,
                    last_seen_at: r.get(12)?,
                })
            },
        )?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// Operator update (CLI or WebUI admin) for Pin / Edit / Activate / Reject.
pub fn update_scope_jargon_admin_conn(
    conn: &Connection,
    jargon_id: i64,
    status: Option<JargonStatus>,
    meaning: Option<&str>,
    now_ts: i64,
) -> Result<bool, MemoryError> {
    let existing: Option<(String, String)> = conn
        .query_row(
            "SELECT status, meaning FROM scope_jargon WHERE jargon_id = ?1",
            params![jargon_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    let Some((cur_status, cur_meaning)) = existing else {
        return Ok(false);
    };
    let next_status = status.map(|s| s.as_str().to_string()).unwrap_or(cur_status);
    let next_meaning = match meaning {
        Some(raw) => sanitize_jargon_meaning(raw).ok_or_else(|| {
            MemoryError::PolicyViolation(
                "jargon meaning must be non-empty and free of persona-override directives"
                    .to_string(),
            )
        })?,
        None => cur_meaning,
    };
    if matches!(next_status.as_str(), "ACTIVE" | "PINNED") && next_meaning.trim().is_empty() {
        return Err(MemoryError::PolicyViolation(
            "cannot activate or pin a jargon entry with empty meaning".to_string(),
        ));
    }
    let changed = conn.execute(
        "UPDATE scope_jargon
         SET status = ?1, meaning = ?2, needs_reverify = 0, last_seen_at = ?3
         WHERE jargon_id = ?4",
        params![next_status, next_meaning, now_ts, jargon_id],
    )?;
    Ok(changed > 0)
}
