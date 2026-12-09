//! Scoped knowledge packs, Lorebook frontmatter & sticky matching, and actor alias anti-spoofing.

use crate::core::types::{
    ActiveScope, GroupAnnouncement, GroupRosterMember, WikiChunkHit, WikiFilename,
};
use crate::memory::store::{
    MemoryError, ScopedMemoryStore, format_wiki_embed_text, sha256_hex,
    split_markdown_chunks_for_file,
};
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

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

    /// Cold-start roster sync (RFC-0004 Pillar 1): records sanitized group member nicknames and cards
    /// into `actor_aliases` with baseline `last_seen_at = 1` (never overriding active speaker timestamps
    /// and NEVER mutating or overwriting `people.md` or `<!-- pin -->` cards).
    pub fn sync_cold_start_roster_aliases(
        &self,
        scope: &ActiveScope,
        members: &[GroupRosterMember],
    ) -> Result<usize, MemoryError> {
        if !scope.is_group() || members.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        let scope_key = scope.to_key();
        let mut inserted = 0usize;
        for m in members {
            let aid = m.actor_id.trim();
            if aid.is_empty() {
                continue;
            }
            let candidates = [m.card.as_deref(), Some(m.nickname.as_str())];
            for raw in candidates.into_iter().flatten() {
                let Some(alias) = sanitize_actor_alias(raw, aid) else {
                    continue;
                };
                let norm = normalize_alias(&alias);
                if norm.is_empty() {
                    continue;
                }
                // `INSERT OR IGNORE` preserves existing active `last_seen_at`!
                let changed = tx.execute(
                    "INSERT OR IGNORE INTO actor_aliases
                       (scope, actor_id, alias, alias_norm, last_seen_at)
                     VALUES (?1, ?2, ?3, ?4, 1)",
                    params![scope_key, aid, alias, norm],
                )?;
                if changed > 0 {
                    tx.execute(
                        "DELETE FROM actor_aliases
                         WHERE scope = ?1 AND actor_id = ?2
                           AND alias_norm NOT IN (
                             SELECT alias_norm FROM actor_aliases
                             WHERE scope = ?1 AND actor_id = ?2
                             ORDER BY last_seen_at DESC
                             LIMIT ?3
                           )",
                        params![scope_key, aid, MAX_ALIASES_PER_ACTOR],
                    )?;
                    inserted += changed;
                }
            }
        }
        tx.commit()?;
        Ok(inserted)
    }

    /// Writes sanitized group announcements into read-only scope knowledge
    /// (`data/knowledge/groups/<platform>/<id>/group_announcements.md`) with trigger-gated Lorebook
    /// frontmatter (`always: false`) so announcements cause 0 Zone 2 token bloat and are recalled on demand.
    /// Rejects any announcement containing persona-override directives.
    pub fn write_group_announcements_knowledge(
        &self,
        scope: &ActiveScope,
        announcements: &[GroupAnnouncement],
    ) -> Result<(PathBuf, usize), MemoryError> {
        let ActiveScope::Group { platform, id } = scope else {
            return Err(MemoryError::PolicyViolation(
                "group announcements sync is only valid for group scopes".to_string(),
            ));
        };
        let mut clean_items: Vec<String> = Vec::new();
        for ann in announcements.iter().take(12) {
            let cleaned: String = ann
                .text
                .chars()
                .filter(|c| !c.is_control() || matches!(c, '\n' | '\t'))
                .collect();
            let trimmed = cleaned.trim();
            if trimmed.is_empty() || crate::persona::is_persona_override_directive(trimmed) {
                continue;
            }
            let clipped: String = trimmed.chars().take(600).collect();
            let clean_id: String = ann
                .id
                .chars()
                .filter(|c| !c.is_control() && *c != '#' && *c != '\r' && *c != '\n')
                .take(48)
                .collect();
            let safe_id = if clean_id.trim().is_empty() {
                "notice"
            } else {
                clean_id.trim()
            };
            let header = match ann.publish_ts {
                Some(ts) if ts > 0 => format!("## 公告 {safe_id} ({ts})"),
                _ => format!("## 公告 {safe_id}"),
            };
            clean_items.push(format!("{header}\n{clipped}"));
        }
        fs::create_dir_all(self.knowledge_root())?;
        let canon_root = fs::canonicalize(self.knowledge_root())?;
        let dir = self.knowledge_root().join("groups").join(platform).join(id);
        fs::create_dir_all(&dir)?;
        let canon_dir = fs::canonicalize(&dir)?;
        if !canon_dir.starts_with(&canon_root) || !canon_dir.is_dir() {
            return Err(MemoryError::PolicyViolation(format!(
                "group announcements directory escaped knowledge_root confinement: {}",
                dir.display()
            )));
        }
        let out_path = canon_dir.join("group_announcements.md");
        let mut content = String::from(
            "---\n\
             always: false\n\
             triggers:\n\
               - 群公告\n\
               - 群规\n\
               - 置顶\n\
               - 公告\n\
               - notice\n\
               - announcement\n\
               - rule\n\
             ---\n\n\
             # 群公告（同步自平台，只读参考）\n\n",
        );
        if clean_items.is_empty() {
            content.push_str("（当前暂无有效群公告）\n");
        } else {
            content.push_str(&clean_items.join("\n\n"));
            content.push('\n');
        }
        let tmp_path = canon_dir.join(".group_announcements.md.tmp");
        fs::write(&tmp_path, &content)?;
        fs::rename(&tmp_path, &out_path)?;
        self.sync_knowledge_for_scope(scope, &[])?;
        Ok((out_path, clean_items.len()))
    }
}
