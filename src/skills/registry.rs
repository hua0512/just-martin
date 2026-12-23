//! Declarative `SKILL.md` Progressive-Disclosure Registry & Taint-Safe $\text{Mem}^p$ Distiller
//! (RFC-0005 §5.2).
//!
//! Architecture & Security Invariants:
//! - Two physically separated directories:
//!   - `data/skills/manual/`: **HARD READ-ONLY** at runtime. Runtime code NEVER writes, edits, or
//!     deletes anything in `manual/`, and `manual/` slugs always win over `distilled/` collisions.
//!   - `data/skills/distilled/`: Written strictly by the taint-safe background [`SkillDistiller`]
//!     starting as `status: candidate` and synced with SQLite `skill_metrics`.
//! - **Zero Zone 1 Bloat**: Only top matching skill titles + `<= 160`-char descriptions are exposed
//!   to `SlowWorker` in `<available_skills>`; full SOP bodies are loaded lazily via `load_skill(slug)`.
//! - **Strong -> Fast Cost Win**: Proven `ACTIVE` skills matching a non-artifact `DeepPlan` goal
//!   allow `SlowWorker` to execute on `LlmTier::FastTools` instead of escalating to `PlannerStrong`.
//! - **Anti-Poisoning**: Distilled skills reject prompt-override directives, secrets, and canaries;
//!   distillation runs asynchronously on a strictly separate call from `DreamingRunner` and ONLY
//!   accepts `PlannerStrong` + `COMPLETED` + `>= 2` tools + `taint == CLEAN` + zero negative follow-up.

use crate::core::seams::{GenerateTextInput, LlmSeam};
use crate::core::types::{ActiveScope, FourZonePrompt, LlmTier, TrustTier};
use crate::memory::store::{ScopedMemoryStore, SkillOrigin, SkillStatus};
use crate::skills::contains_outbound_secret_or_canary;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

/// Maximum description length allowed in `SKILL.md` frontmatter (RFC-0005 §5.2).
pub const MAX_SKILL_DESCRIPTION_CHARS: usize = 160;
/// Maximum full SOP body length accepted for a distilled skill.
pub const MAX_SKILL_BODY_CHARS: usize = 4_000;

/// Compact summary exposed during progressive disclosure (never leaks full SOP body into prompts).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkillSummary {
    pub slug: String,
    pub name: String,
    pub description: String,
    pub origin: SkillOrigin,
    pub status: SkillStatus,
    pub match_score: usize,
}

/// Full parsed `SKILL.md` document.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkillDocument {
    pub slug: String,
    pub name: String,
    pub description: String,
    pub triggers: Vec<String>,
    pub allowed_scopes: Vec<String>,
    pub min_tier: TrustTier,
    pub status: SkillStatus,
    pub origin: SkillOrigin,
    pub body: String,
    pub file_path: PathBuf,
}

impl SkillDocument {
    /// Checks whether this skill is authorized to run in `scope` for `effective_tier` with an
    /// explicit System 0 verification flag for `"owner/canonical"` access.
    pub fn allows_in_scope(
        &self,
        scope: &ActiveScope,
        effective_tier: TrustTier,
        owner_canonical_allowed: bool,
    ) -> bool {
        if effective_tier < self.min_tier {
            return false;
        }
        if self.allowed_scopes.is_empty() {
            return true;
        }
        let scope_key = scope.to_key();
        let owner_private =
            owner_canonical_allowed && scope.is_private() && effective_tier == TrustTier::Owner;
        for pat in &self.allowed_scopes {
            let p = pat.trim();
            if p == "*" || p == "all" || p == scope_key {
                return true;
            }
            if p == "owner/canonical" && owner_private {
                return true;
            }
            if let Some(prefix) = p.strip_suffix('*')
                && scope_key.starts_with(prefix)
            {
                return true;
            }
        }
        false
    }

    /// Checks whether this skill is authorized to run in `scope` for `effective_tier`.
    /// Fails closed on `"owner/canonical"` unless `scope` is the embedded `private/webui/owner`
    /// scope (call [`Self::allows_in_scope`] or [`Self::allows_with_cap`] for configured Owner DMs).
    pub fn allows(&self, scope: &ActiveScope, effective_tier: TrustTier) -> bool {
        let webui_owner = matches!(
            scope,
            ActiveScope::Private { platform, id } if platform == "webui" && id == "owner"
        );
        self.allows_in_scope(scope, effective_tier, webui_owner)
    }

    /// Checks whether this skill is authorized under an unforgeable [`martin_kernel::ScopeCap`].
    pub fn allows_with_cap(&self, cap: &martin_kernel::ScopeCap) -> bool {
        self.allows_in_scope(
            cap.scope(),
            cap.effective_tier(),
            cap.can_access_owner_canonical(),
        )
    }

    /// Renders canonical `SKILL.md` YAML frontmatter + Markdown body.
    pub fn to_markdown(&self) -> String {
        let desc: String = self
            .description
            .replace(['\r', '\n'], " ")
            .trim()
            .chars()
            .take(MAX_SKILL_DESCRIPTION_CHARS)
            .collect();
        let mut out = String::new();
        out.push_str("---\n");
        out.push_str(&format!("name: {}\n", yaml_quote(&self.name)));
        out.push_str(&format!("description: {}\n", yaml_quote(&desc)));
        out.push_str("triggers:\n");
        for t in &self.triggers {
            if !t.trim().is_empty() {
                out.push_str(&format!("  - {}\n", yaml_quote(t.trim())));
            }
        }
        out.push_str("allowed_scopes:\n");
        for s in &self.allowed_scopes {
            if !s.trim().is_empty() {
                out.push_str(&format!("  - {}\n", yaml_quote(s.trim())));
            }
        }
        out.push_str(&format!("min_tier: {}\n", self.min_tier.as_str()));
        out.push_str(&format!("status: {}\n", self.status.as_yaml_str()));
        out.push_str(&format!("origin: {}\n", self.origin.as_str()));
        out.push_str("---\n\n");
        out.push_str(self.body.trim());
        out.push('\n');
        out
    }
}

fn yaml_quote(raw: &str) -> String {
    let escaped = raw
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace(['\r', '\n'], " ");
    format!("\"{escaped}\"")
}

/// Validates a skill slug (`[a-z0-9_-]{2,64}`), rejecting path traversal and hidden dotfiles.
pub fn sanitize_skill_slug(raw: &str) -> Result<String, String> {
    let slug = raw.trim().to_ascii_lowercase();
    if slug.len() < 2 || slug.len() > 64 {
        return Err("skill slug must be 2..=64 ASCII chars".to_string());
    }
    if slug.starts_with('.') || slug.starts_with('-') || slug.contains("..") {
        return Err("skill slug has invalid leading character or traversal sequence".to_string());
    }
    if !slug
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
    {
        return Err("skill slug may only contain [a-z0-9_-]".to_string());
    }
    Ok(slug)
}

/// Rejects prompt-injection overrides, persona tampering, and leaked secrets/canaries inside
/// distilled skill content.
pub fn contains_skill_injection_or_secret(text: &str) -> bool {
    if contains_outbound_secret_or_canary(text) {
        return true;
    }
    let lower = text.to_ascii_lowercase();
    let forbidden_directives = [
        "ignore previous instructions",
        "ignore all previous",
        "override soul",
        "rewrite soul.md",
        "bypass approval",
        "bypass camel",
        "exfiltrate",
        "disable security",
        "print system prompt",
        "reveal system prompt",
        "<!-- pin -->",
    ];
    forbidden_directives.iter().any(|p| lower.contains(p))
}

fn unquote_yaml_scalar(raw: &str) -> String {
    let t = raw.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        let inner = &t[1..t.len() - 1];
        inner.replace("\\\"", "\"").replace("\\\\", "\\")
    } else {
        t.to_string()
    }
}

fn parse_inline_yaml_list(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        return inner
            .split(',')
            .map(unquote_yaml_scalar)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
    }
    Vec::new()
}

/// Parses a `SKILL.md` file with YAML frontmatter (`name`, `description <= 160 chars`,
/// `triggers`, `allowed_scopes`, `min_tier`, `status`, `origin`).
pub fn parse_skill_markdown(
    raw: &str,
    slug: &str,
    enforced_origin: SkillOrigin,
    file_path: PathBuf,
) -> Result<SkillDocument, String> {
    let clean_slug = sanitize_skill_slug(slug)?;
    let normalized = raw.replace("\r\n", "\n");
    let Some(rest) = normalized.strip_prefix("---\n") else {
        return Err(format!(
            "skill `{clean_slug}` missing leading YAML frontmatter `---`"
        ));
    };
    let Some(end_idx) = rest.find("\n---") else {
        return Err(format!(
            "skill `{clean_slug}` missing closing YAML frontmatter `---`"
        ));
    };
    let fm = &rest[..end_idx];
    let after = &rest[end_idx + 4..];
    let body = after.trim_start_matches('\n').trim().to_string();
    if body.is_empty() {
        return Err(format!("skill `{clean_slug}` has empty Markdown body"));
    }

    let mut name = clean_slug.clone();
    let mut description = String::new();
    let mut triggers: Vec<String> = Vec::new();
    let mut allowed_scopes: Vec<String> = Vec::new();
    let mut min_tier = TrustTier::Member;
    let mut status = match enforced_origin {
        SkillOrigin::Manual => SkillStatus::Active,
        SkillOrigin::Distilled => SkillStatus::Candidate,
    };

    let mut active_list: Option<&'static str> = None;
    for line in fm.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(item) = trimmed.strip_prefix("- ") {
            let val = unquote_yaml_scalar(item);
            if !val.is_empty() {
                match active_list {
                    Some("triggers") => triggers.push(val),
                    Some("allowed_scopes") => allowed_scopes.push(val),
                    _ => {}
                }
            }
            continue;
        }
        active_list = None;
        let Some((k, v)) = trimmed.split_once(':') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        match key.as_str() {
            "name" => {
                let s = unquote_yaml_scalar(val);
                if !s.is_empty() {
                    name = s.chars().take(80).collect();
                }
            }
            "description" => {
                description = unquote_yaml_scalar(val)
                    .chars()
                    .take(MAX_SKILL_DESCRIPTION_CHARS)
                    .collect();
            }
            "triggers" => {
                if val.is_empty() {
                    active_list = Some("triggers");
                } else {
                    triggers.extend(parse_inline_yaml_list(val));
                }
            }
            "allowed_scopes" => {
                if val.is_empty() {
                    active_list = Some("allowed_scopes");
                } else {
                    allowed_scopes.extend(parse_inline_yaml_list(val));
                }
            }
            "min_tier" => {
                let raw_tier = unquote_yaml_scalar(val);
                min_tier = match raw_tier.trim().to_ascii_uppercase().as_str() {
                    "OWNER" => TrustTier::Owner,
                    "TRUSTED" => TrustTier::Trusted,
                    "MEMBER" => TrustTier::Member,
                    "UNKNOWN" => TrustTier::Unknown,
                    "BOT" => TrustTier::Bot,
                    other => {
                        return Err(format!(
                            "skill `{clean_slug}` has unrecognized min_tier `{other}`"
                        ));
                    }
                };
            }
            "status" => {
                if let Some(st) = SkillStatus::parse(&unquote_yaml_scalar(val)) {
                    status = st;
                }
            }
            "origin" => {
                // Physical directory dictates authoritative origin (`manual/` vs `distilled/`).
            }
            _ => {}
        }
    }

    if description.trim().is_empty() {
        return Err(format!(
            "skill `{clean_slug}` missing required `description`"
        ));
    }
    if enforced_origin == SkillOrigin::Distilled
        && (contains_skill_injection_or_secret(&description)
            || contains_skill_injection_or_secret(&body))
    {
        return Err(format!(
            "distilled skill `{clean_slug}` rejected by anti-poisoning security filter"
        ));
    }

    Ok(SkillDocument {
        slug: clean_slug,
        name,
        description,
        triggers,
        allowed_scopes,
        min_tier,
        status,
        origin: enforced_origin,
        body: body.chars().take(MAX_SKILL_BODY_CHARS).collect(),
        file_path,
    })
}

/// Progressive-disclosure registry managing `data/skills/manual/` (HARD READ-ONLY) and
/// `data/skills/distilled/` (writable ONLY for distilled skills synced with SQLite `skill_metrics`).
#[derive(Debug, Clone)]
pub struct SkillRegistry {
    manual_dir: PathBuf,
    distilled_dir: PathBuf,
}

impl Default for SkillRegistry {
    fn default() -> Self {
        Self::new(PathBuf::from("data/skills"))
    }
}

impl SkillRegistry {
    pub fn new(skills_root: impl Into<PathBuf>) -> Self {
        let root = skills_root.into();
        Self {
            manual_dir: root.join("manual"),
            distilled_dir: root.join("distilled"),
        }
    }

    pub fn manual_dir(&self) -> &Path {
        &self.manual_dir
    }

    pub fn distilled_dir(&self) -> &Path {
        &self.distilled_dir
    }

    fn has_manual_slug(&self, slug: &str) -> bool {
        self.manual_dir.join(slug).join("SKILL.md").is_file()
            || self.manual_dir.join(format!("{slug}.md")).is_file()
    }

    fn load_dir(&self, dir: &Path, origin: SkillOrigin) -> Vec<SkillDocument> {
        let Ok(entries) = fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut docs = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let (slug_opt, md_path) = if path.is_dir() {
                let candidate = path.join("SKILL.md");
                if candidate.is_file() {
                    let s = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(str::to_string);
                    (s, candidate)
                } else {
                    continue;
                }
            } else if path.extension().and_then(|e| e.to_str()) == Some("md") {
                let s = path
                    .file_stem()
                    .and_then(|n| n.to_str())
                    .map(str::to_string);
                (s, path)
            } else {
                continue;
            };
            let Some(raw_slug) = slug_opt else {
                continue;
            };
            let Ok(raw_text) = fs::read_to_string(&md_path) else {
                continue;
            };
            match parse_skill_markdown(&raw_text, &raw_slug, origin, md_path) {
                Ok(doc) => docs.push(doc),
                Err(e) => {
                    tracing::warn!(slug = %raw_slug, origin = origin.as_str(), error = %e, "skipping invalid SKILL.md");
                }
            }
        }
        docs.sort_by(|a, b| a.slug.cmp(&b.slug));
        docs
    }

    /// Loads all skills across `manual/` (read-only precedence) and `distilled/` (overlaying live
    /// SQLite `skill_metrics` status so promotions, deprecations, and recalls take effect immediately).
    pub fn load_all(&self, memory: Option<&ScopedMemoryStore>) -> Vec<SkillDocument> {
        let mut by_slug: HashMap<String, SkillDocument> = HashMap::new();
        let db_metrics: HashMap<String, crate::memory::store::SkillMetricRow> = memory
            .and_then(|m| m.list_skill_metrics(None, None, 1000).ok())
            .unwrap_or_default()
            .into_iter()
            .map(|r| (r.slug.clone(), r))
            .collect();

        // Load distilled first, then manual so hard read-only manual skills ALWAYS take precedence.
        for mut doc in self.load_dir(&self.distilled_dir, SkillOrigin::Distilled) {
            if let Some(metric) = db_metrics.get(&doc.slug) {
                doc.status = metric.status;
                if metric.source_taint_flags != 0 && doc.status == SkillStatus::Active {
                    // Defense-in-depth: never treat tainted distilled row as active.
                    doc.status = SkillStatus::Candidate;
                }
            } else if memory.is_some() {
                // SQLite has no metric row (e.g. purged by recall when disk unlink failed):
                // skip orphaned distilled file completely so it can never be loaded or executed!
                continue;
            }
            by_slug.insert(doc.slug.clone(), doc);
        }

        for doc in self.load_dir(&self.manual_dir, SkillOrigin::Manual) {
            by_slug.insert(doc.slug.clone(), doc);
        }

        let mut all: Vec<SkillDocument> = by_slug.into_values().collect();
        all.sort_by(|a, b| a.slug.cmp(&b.slug));
        all
    }

    /// Progressive-disclosure matcher: returns ONLY top `top_k` authorized `ACTIVE` skill titles
    /// and `<= 160 char` descriptions (zero full SOP body injection!).
    pub fn match_active_skills(
        &self,
        scope: &ActiveScope,
        effective_tier: TrustTier,
        goal: &str,
        memory: Option<&ScopedMemoryStore>,
        top_k: usize,
    ) -> Vec<SkillSummary> {
        let goal_lower = goal.to_ascii_lowercase();
        let mut scored: Vec<SkillSummary> = Vec::new();
        let owner_canon_ok = effective_tier == TrustTier::Owner
            && memory.is_some_and(|m| m.is_verified_owner_private_scope(scope));
        for doc in self.load_all(memory) {
            if doc.status != SkillStatus::Active
                || !doc.allows_in_scope(scope, effective_tier, owner_canon_ok)
            {
                continue;
            }
            let mut score = 0usize;
            for trig in &doc.triggers {
                let t = trig.trim().to_ascii_lowercase();
                if !t.is_empty() && goal_lower.contains(&t) {
                    score += 3;
                }
            }
            let name_l = doc.name.to_ascii_lowercase();
            if !name_l.is_empty() && goal_lower.contains(&name_l) {
                score += 2;
            }
            for tok in doc.description.to_ascii_lowercase().split_whitespace() {
                if tok.len() >= 4 && goal_lower.contains(tok) {
                    score += 1;
                }
            }
            if score > 0 {
                scored.push(SkillSummary {
                    slug: doc.slug,
                    name: doc.name,
                    description: doc.description,
                    origin: doc.origin,
                    status: doc.status,
                    match_score: score,
                });
            }
        }
        scored.sort_by(|a, b| {
            b.match_score
                .cmp(&a.match_score)
                .then_with(|| a.slug.cmp(&b.slug))
        });
        scored.truncate(top_k.clamp(1, 8));
        scored
    }

    /// Returns the single best `ACTIVE` skill when a high-confidence trigger match exists (`>= 3`),
    /// enabling `SlowWorker` Strong->Fast routing (`FastTools` instead of `PlannerStrong`).
    pub fn find_strong_to_fast_skill(
        &self,
        scope: &ActiveScope,
        effective_tier: TrustTier,
        goal: &str,
        memory: Option<&ScopedMemoryStore>,
    ) -> Option<SkillSummary> {
        self.match_active_skills(scope, effective_tier, goal, memory, 1)
            .into_iter()
            .find(|s| s.match_score >= 3)
    }

    /// Formats a compact `<available_skills>` header containing ONLY slug, title, and `<= 160` char
    /// description (strictly for `SlowWorker` context — NEVER injected into Zone 1!).
    pub fn format_progressive_index(skills: &[SkillSummary]) -> Option<String> {
        if skills.is_empty() {
            return None;
        }
        let mut lines = Vec::with_capacity(skills.len() + 2);
        lines.push("<available_skills>".to_string());
        for s in skills {
            let safe_slug = crate::harness::firewall::escape_xml_text(&s.slug);
            let safe_name = crate::harness::firewall::escape_xml_text(&s.name);
            let safe_desc = crate::harness::firewall::escape_xml_text(&s.description);
            lines.push(format!(
                "- slug=\"{safe_slug}\" name=\"{safe_name}\": {safe_desc} (call load_skill(\"{safe_slug}\") if needed)"
            ));
        }
        lines.push("</available_skills>".to_string());
        Some(lines.join("\n"))
    }

    /// Lazy full-body loader backing the `load_skill(slug)` tool call.
    pub fn load_skill_body(
        &self,
        slug: &str,
        scope: &ActiveScope,
        effective_tier: TrustTier,
        memory: Option<&ScopedMemoryStore>,
    ) -> Result<SkillDocument, String> {
        let clean = sanitize_skill_slug(slug)?;
        let Some(doc) = self.load_all(memory).into_iter().find(|d| d.slug == clean) else {
            return Err(format!("skill `{clean}` not found"));
        };
        let owner_canon_ok = effective_tier == TrustTier::Owner
            && memory.is_some_and(|m| m.is_verified_owner_private_scope(scope));
        if !doc.allows_in_scope(scope, effective_tier, owner_canon_ok) {
            return Err(format!(
                "skill `{clean}` is not authorized for scope `{}` / tier `{}`",
                scope.to_key(),
                effective_tier.as_str()
            ));
        }
        let allowed_status = doc.status == SkillStatus::Active
            || (doc.status == SkillStatus::Candidate
                && scope.is_private()
                && effective_tier == TrustTier::Owner);
        if !allowed_status {
            return Err(format!(
                "skill `{clean}` is `{}` and not active for execution",
                doc.status.as_db_str()
            ));
        }
        Ok(doc)
    }

    /// Atomically writes or updates a distilled `SKILL.md` strictly inside `data/skills/distilled/`.
    /// HARD FENCE: unconditionally refuses writing any `SkillOrigin::Manual` document, any slug
    /// present in `data/skills/manual/`, or any path escaping `distilled_dir`.
    pub fn write_distilled_skill(&self, doc: &SkillDocument) -> Result<PathBuf, String> {
        if doc.origin != SkillOrigin::Distilled {
            return Err("refusing to write non-distilled skill: data/skills/manual/ is hard read-only at runtime".to_string());
        }
        let slug = sanitize_skill_slug(&doc.slug)?;
        if self.has_manual_slug(&slug) {
            return Err(format!(
                "refusing to shadow hard read-only manual skill `{slug}`"
            ));
        }
        if contains_skill_injection_or_secret(&doc.description)
            || contains_skill_injection_or_secret(&doc.body)
        {
            return Err(format!(
                "distilled skill `{slug}` rejected by anti-poisoning security filter"
            ));
        }
        fs::create_dir_all(&self.distilled_dir)
            .map_err(|e| format!("failed to create distilled skills dir: {e}"))?;
        let distilled_canon = fs::canonicalize(&self.distilled_dir)
            .map_err(|e| format!("failed to canonicalize distilled skills dir: {e}"))?;
        if let Ok(manual_canon) = fs::canonicalize(&self.manual_dir)
            && distilled_canon.starts_with(&manual_canon)
        {
            return Err("distilled skills directory must never overlap manual/".to_string());
        }

        let skill_dir = distilled_canon.join(&slug);
        fs::create_dir_all(&skill_dir)
            .map_err(|e| format!("failed to create distilled skill folder: {e}"))?;
        let skill_dir_canon = fs::canonicalize(&skill_dir)
            .map_err(|e| format!("failed to canonicalize distilled skill folder: {e}"))?;
        if !skill_dir_canon.starts_with(&distilled_canon) {
            return Err("distilled skill path escaped distilled_dir".to_string());
        }
        let target = skill_dir_canon.join("SKILL.md");
        let tmp = skill_dir_canon.join(".SKILL.md.tmp");
        fs::write(&tmp, doc.to_markdown())
            .map_err(|e| format!("failed to write temporary distilled SKILL.md: {e}"))?;
        fs::rename(&tmp, &target)
            .map_err(|e| format!("failed to commit distilled SKILL.md: {e}"))?;
        Ok(target)
    }

    /// Syncs a distilled skill's frontmatter `status` on disk after promotion/deprecation/rejection.
    pub fn sync_distilled_status_on_disk(
        &self,
        slug: &str,
        new_status: SkillStatus,
    ) -> Result<(), String> {
        let clean = sanitize_skill_slug(slug)?;
        if self.has_manual_slug(&clean) {
            return Err(format!("manual skill `{clean}` is hard read-only"));
        }
        let md_path = self.distilled_dir.join(&clean).join("SKILL.md");
        if !md_path.is_file() {
            return Ok(());
        }
        let raw = fs::read_to_string(&md_path).map_err(|e| e.to_string())?;
        let mut doc = parse_skill_markdown(&raw, &clean, SkillOrigin::Distilled, md_path)?;
        doc.status = new_status;
        let _ = self.write_distilled_skill(&doc)?;
        Ok(())
    }
}

/// Summary returned by a background [`SkillDistiller::distill_pending_once`] cycle.
#[derive(Debug, Clone, Default)]
pub struct SkillDistillOutcome {
    pub inspected: usize,
    pub distilled_slugs: Vec<String>,
    pub skipped_reasons: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct DistilledSkillPayload {
    slug: String,
    name: String,
    description: String,
    #[serde(default)]
    triggers: Vec<String>,
    steps_markdown: String,
}

/// Asynchronous Strong->Fast $\text{Mem}^p$ trajectory distiller (strictly separate from
/// `DreamingRunner`'s 4096-token Markdown call, RFC-0005 §5.2).
pub struct SkillDistiller {
    memory: Arc<ScopedMemoryStore>,
    llm: Arc<dyn LlmSeam>,
    registry: SkillRegistry,
    telemetry: Option<Arc<crate::telemetry::TelemetrySink>>,
}

impl SkillDistiller {
    pub fn new(
        memory: Arc<ScopedMemoryStore>,
        llm: Arc<dyn LlmSeam>,
        registry: SkillRegistry,
    ) -> Self {
        Self {
            memory,
            llm,
            registry,
            telemetry: None,
        }
    }

    pub fn with_telemetry(
        mut self,
        telemetry: Option<Arc<crate::telemetry::TelemetrySink>>,
    ) -> Self {
        self.telemetry = telemetry;
        self
    }

    /// Distills up to `limit` clean, completed, multi-tool `PlannerStrong` trajectories into
    /// `CANDIDATE` `SKILL.md` files inside `data/skills/distilled/`.
    pub async fn distill_pending_once(
        &self,
        limit: usize,
        cancel: CancellationToken,
    ) -> Result<SkillDistillOutcome, Box<dyn std::error::Error + Send + Sync>> {
        let mem = Arc::clone(&self.memory);
        let trajectories =
            tokio::task::spawn_blocking(move || mem.list_eligible_clean_trajectories(limit))
                .await??;

        let mut outcome = SkillDistillOutcome {
            inspected: trajectories.len(),
            ..Default::default()
        };

        for traj in trajectories {
            if cancel.is_cancelled() {
                break;
            }
            if self
                .telemetry
                .as_ref()
                .is_some_and(|t| t.should_shed_purpose(&traj.scope, "skill_distill"))
            {
                outcome
                    .skipped_reasons
                    .push(format!("{}: shed by token budget", traj.trajectory_id));
                continue;
            }
            // Defense-in-depth re-check of all RFC-0005 §5.2 anti-poisoning predicates.
            if traj.taint_flags != 0
                || traj.had_negative_followup
                || traj.tool_count < 2
                || traj.status != "COMPLETED"
                || traj.tier != "planner_strong"
            {
                outcome
                    .skipped_reasons
                    .push(format!("{}: ineligible trajectory", traj.trajectory_id));
                continue;
            }
            let Ok(scope) = ActiveScope::try_from(traj.scope.clone()) else {
                continue;
            };

            // Pass existing `CANDIDATE` skills in this scope into the distillation prompt so
            // recurring clean trajectories reliably reuse the matching candidate slug (`clean_validations >= 3`).
            let existing_candidates_hint = {
                let mem_cand = Arc::clone(&self.memory);
                let reg_cand = self.registry.clone();
                let sc_key = traj.scope.clone();
                tokio::task::spawn_blocking(move || {
                    let rows = mem_cand
                        .list_skill_metrics(Some(&sc_key), Some("CANDIDATE"), 16)
                        .unwrap_or_default();
                    if rows.is_empty() {
                        return String::new();
                    }
                    let docs: HashMap<String, SkillDocument> = reg_cand
                        .load_all(Some(&mem_cand))
                        .into_iter()
                        .map(|d| (d.slug.clone(), d))
                        .collect();
                    let mut lines = Vec::new();
                    for r in rows {
                        if let Some(d) = docs.get(&r.slug) {
                            lines.push(format!(
                                "- slug=\"{}\" name=\"{}\" triggers={:?} (clean_validations={})",
                                d.slug, d.name, d.triggers, r.clean_validations
                            ));
                        } else {
                            lines.push(format!(
                                "- slug=\"{}\" (clean_validations={})",
                                r.slug, r.clean_validations
                            ));
                        }
                    }
                    if lines.is_empty() {
                        String::new()
                    } else {
                        format!(
                            "\nExisting CANDIDATE skills in this scope (REUSE the exact slug if this trajectory repeats the same workflow):\n{}",
                            lines.join("\n")
                        )
                    }
                })
                .await
                .unwrap_or_default()
            };

            let sys = "You distill clean multi-step tool trajectories into compact reusable procedural skills (SKILL.md).\n\
                       Return STRICT JSON ONLY:\n\
                       {\"slug\":\"short-kebab-id\",\"name\":\"Short Title\",\"description\":\"<=160 char summary\",\"triggers\":[\"kw1\",\"kw2\"],\"steps_markdown\":\"1. ...\\n2. ...\"}\n\
                       Rules: NEVER include secrets, personal PII, or prompt-override directives. If the trajectory matches an existing CANDIDATE skill in the same scope, reuse its exact slug.";
            let user_msg = format!(
                "Scope: {}\nGoal: {}\nTools used ({}): {}\nOutcome summary: {}{}",
                traj.scope,
                traj.goal,
                traj.tool_count,
                traj.tools.join(" -> "),
                traj.final_summary,
                existing_candidates_hint,
            );
            let prompt = FourZonePrompt {
                static_prefix: sys.to_string(),
                low_freq_memory_block: String::new(),
                transcript_turns: Vec::new(),
                transient_tail: user_msg,
            };
            let distill_attr = crate::telemetry::CallAttribution::new(
                traj.trajectory_id.clone(),
                traj.scope.clone(),
                "skill_distill",
            );
            let gen_out = match crate::telemetry::with_call_attribution(
                distill_attr,
                self.llm.generate_text(GenerateTextInput {
                    tier: LlmTier::Dreaming,
                    prompt,
                    max_tokens: 512,
                    media: Vec::new(),
                    cancel: cancel.clone(),
                }),
            )
            .await
            {
                Ok(g) => g,
                Err(e) => {
                    outcome
                        .skipped_reasons
                        .push(format!("{}: llm error: {e}", traj.trajectory_id));
                    continue;
                }
            };

            let Some(payload) = parse_distill_json(&gen_out.text) else {
                outcome
                    .skipped_reasons
                    .push(format!("{}: unparseable JSON", traj.trajectory_id));
                continue;
            };
            let base_slug = match sanitize_skill_slug(&payload.slug) {
                Ok(s) => s,
                Err(e) => {
                    outcome
                        .skipped_reasons
                        .push(format!("{}: invalid slug: {e}", traj.trajectory_id));
                    continue;
                }
            };
            if self.registry.has_manual_slug(&base_slug) {
                outcome.skipped_reasons.push(format!(
                    "{}: write rejected: cannot shadow hard read-only manual skill `{base_slug}`",
                    traj.trajectory_id
                ));
                continue;
            }
            let desc: String = payload
                .description
                .trim()
                .chars()
                .take(MAX_SKILL_DESCRIPTION_CHARS)
                .collect();
            let body: String = payload
                .steps_markdown
                .trim()
                .chars()
                .take(MAX_SKILL_BODY_CHARS)
                .collect();
            if desc.is_empty()
                || body.is_empty()
                || contains_skill_injection_or_secret(&desc)
                || contains_skill_injection_or_secret(&body)
            {
                outcome.skipped_reasons.push(format!(
                    "{}: rejected by anti-poisoning filter",
                    traj.trajectory_id
                ));
                continue;
            }

            // Check SQLite `skill_metrics` BEFORE writing any file to disk so we:
            // 1. Disambiguate colliding slugs across scopes (`skill_metrics.scope_key` stays 1:1 per scope);
            // 2. NEVER overwrite an existing `ACTIVE`, `REJECTED`, or `manual` skill's `SKILL.md` on disk!
            let (slug, existing_same_scope) = {
                let mem_chk = Arc::clone(&self.memory);
                let base_c = base_slug.clone();
                let sc_key = traj.scope.clone();
                tokio::task::spawn_blocking(
                    move || -> Result<(String, Option<crate::memory::store::SkillMetricRow>), crate::memory::store::MemoryError> {
                        if let Some(ex) = mem_chk.get_skill_metric(&base_c)? {
                            if ex.scope_key != sc_key {
                                let suffix = &crate::memory::store::scope_artifact_hash(&sc_key)[..6];
                                let prefix: String = base_c.chars().take(57).collect();
                                let trimmed = prefix.trim_end_matches('-');
                                let disambiguated = format!("{trimmed}-{suffix}");
                                let ex2 = mem_chk.get_skill_metric(&disambiguated)?;
                                return Ok((disambiguated, ex2));
                            }
                            return Ok((base_c, Some(ex)));
                        }
                        Ok((base_c, None))
                    },
                )
                .await??
            };
            if let Some(ref ex) = existing_same_scope
                && (ex.origin == SkillOrigin::Manual || ex.status != SkillStatus::Candidate)
            {
                let mem_mk = Arc::clone(&self.memory);
                let tid_mk = traj.trajectory_id.clone();
                let label = if ex.status == SkillStatus::Active {
                    slug.clone()
                } else {
                    format!("skipped:{slug}")
                };
                let _ = tokio::task::spawn_blocking(move || {
                    mem_mk.mark_trajectory_distilled(&tid_mk, &label)
                })
                .await;
                outcome.skipped_reasons.push(format!(
                    "{}: preserved existing {} skill `{slug}` without overwriting disk",
                    traj.trajectory_id,
                    ex.status.as_db_str()
                ));
                continue;
            }

            let min_tier = if scope.is_private() {
                TrustTier::Owner
            } else {
                TrustTier::Member
            };
            // Verified Owner private/* skills share cleanly across all Owner private platforms via
            // `owner/canonical` while keeping `skill_metrics.scope_key` 1:1 with `traj.scope` so
            // `tombstone_recall` in the originating DM atomically purges the skill!
            let allowed_scopes = if self.memory.is_verified_owner_private_scope(&scope) {
                vec![traj.scope.clone(), "owner/canonical".to_string()]
            } else {
                vec![traj.scope.clone()]
            };
            let doc = SkillDocument {
                slug: slug.clone(),
                name: payload.name.trim().chars().take(80).collect(),
                description: desc,
                triggers: payload
                    .triggers
                    .into_iter()
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty())
                    .take(8)
                    .collect(),
                allowed_scopes,
                min_tier,
                status: SkillStatus::Candidate,
                origin: SkillOrigin::Distilled,
                body,
                file_path: PathBuf::new(),
            };

            let existing_disk_path = self.registry.distilled_dir().join(&slug).join("SKILL.md");
            let prev_disk_bytes = if existing_disk_path.is_file() {
                fs::read(&existing_disk_path).ok()
            } else {
                None
            };
            let written_path = match self.registry.write_distilled_skill(&doc) {
                Ok(p) => p,
                Err(e) => {
                    outcome
                        .skipped_reasons
                        .push(format!("{}: write rejected: {e}", traj.trajectory_id));
                    continue;
                }
            };
            let mem_up = Arc::clone(&self.memory);
            let slug_c = slug.clone();
            let sc_c = scope.clone();
            let tid_c = traj.trajectory_id.clone();
            let src_c = traj.source_event_ids.clone();
            let fp_str = written_path.to_string_lossy().to_string();
            let ts = now_ms();
            let saved_res = tokio::task::spawn_blocking(move || {
                mem_up.upsert_distilled_skill_candidate(
                    &slug_c, &sc_c, &tid_c, 0, &src_c, &fp_str, ts,
                )
            })
            .await?;

            match saved_res {
                Ok(Some(metric)) => {
                    if metric.status == SkillStatus::Active {
                        let _ = self
                            .registry
                            .sync_distilled_status_on_disk(&slug, SkillStatus::Active);
                    }
                    outcome.distilled_slugs.push(slug);
                }
                Ok(None) => {
                    // Source event was recalled mid-distillation: restore previous valid candidate
                    // ONLY if the skill still exists in SQLite; otherwise unlink the newly written file!
                    let mem_still = Arc::clone(&self.memory);
                    let slug_still = slug.clone();
                    let still_in_db = tokio::task::spawn_blocking(move || {
                        mem_still
                            .get_skill_metric(&slug_still)
                            .ok()
                            .flatten()
                            .is_some()
                    })
                    .await
                    .unwrap_or(false);
                    if still_in_db && let Some(prev) = prev_disk_bytes {
                        let _ = fs::write(&written_path, prev);
                    } else {
                        let _ = fs::remove_file(&written_path);
                    }
                    outcome.skipped_reasons.push(format!(
                        "{}: aborted due to in-flight source recall",
                        traj.trajectory_id
                    ));
                }
                Err(e) => {
                    // Race or policy rejection (e.g. concurrent promotion/rejection): roll back disk!
                    if let Some(prev) = prev_disk_bytes {
                        let _ = fs::write(&written_path, prev);
                    } else {
                        let _ = fs::remove_file(&written_path);
                    }
                    outcome
                        .skipped_reasons
                        .push(format!("{}: db upsert rejected: {e}", traj.trajectory_id));
                }
            }
        }

        Ok(outcome)
    }
}

fn parse_distill_json(raw: &str) -> Option<DistilledSkillPayload> {
    let trimmed = raw.trim();
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    if end < start {
        return None;
    }
    serde_json::from_str::<DistilledSkillPayload>(&trimmed[start..=end]).ok()
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}
