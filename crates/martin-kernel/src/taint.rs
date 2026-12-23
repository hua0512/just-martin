//! Zero-Friction CaMeL Information Flow Control (IFC) Taint Lattice & Pre-Committed Sink Envelopes.
//!
//! Enforces deterministic indirect-prompt-injection defense inside System 0 (`martin-kernel`):
//! - [`TaintFlags`]: Monotone bitflag lattice tracking whether any untrusted data (group messages,
//!   web fetches, files/OCR, inbound webhooks, external MCP reads, or non-Owner memory) has entered
//!   the active execution context.
//! - [`ToolEffectClass`]: Effect boundary resolved dynamically *after* expanding meta-tools like
//!   `mcp_invoke` against pinned MCP mutability metadata.
//! - [`SinkEnvelope`]: Immutable destination capability envelope extracted **before step 1** from a
//!   clean Owner DM prompt or Owner-authored `AgentWorkflow`. Tainted runs targeting pre-committed
//!   sinks that pass outbound secret/canary/PII auditing proceed autonomously with zero HITL friction;
//!   all other tainted external side effects deterministically pause for Owner approval.

use crate::scope::{ActiveScope, TrustTier};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt;
use std::ops::{BitOr, BitOrAssign};

/// Immutable monotone taint bitflag lattice carried by every `AgentLoopRunner` execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(transparent)]
#[repr(transparent)]
pub struct TaintFlags(u16);

impl TaintFlags {
    pub const CLEAN: Self = Self(0);
    /// Any `group/*` frame or non-Owner message/dialogue line.
    pub const UNTRUSTED_GROUP_MSG: Self = Self(1 << 0);
    /// `web_search`, `web_fetch`, or pre-fetched public URLs.
    pub const UNTRUSTED_WEB: Self = Self(1 << 1);
    /// `read_attachment`, media captions, or Vision OCR observations.
    pub const UNTRUSTED_FILE: Self = Self(1 << 2);
    /// Inbound HMAC-verified external webhook payload.
    pub const UNTRUSTED_WEBHOOK: Self = Self(1 << 3);
    /// External MCP read observation.
    pub const UNTRUSTED_MCP_READ: Self = Self(1 << 4);
    /// Recalled event/fact originated by non-Owner or webhook.
    pub const UNTRUSTED_MEMORY: Self = Self(1 << 5);

    const ALL_MASK: u16 = Self::UNTRUSTED_GROUP_MSG.0
        | Self::UNTRUSTED_WEB.0
        | Self::UNTRUSTED_FILE.0
        | Self::UNTRUSTED_WEBHOOK.0
        | Self::UNTRUSTED_MCP_READ.0
        | Self::UNTRUSTED_MEMORY.0;

    #[inline]
    pub const fn bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn from_bits_truncate(bits: u16) -> Self {
        Self(bits & Self::ALL_MASK)
    }

    #[inline]
    pub const fn is_clean(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn is_tainted(self) -> bool {
        self.0 != 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns stable human-readable labels for active taint sources.
    pub fn labels(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.contains(Self::UNTRUSTED_GROUP_MSG) {
            out.push("UNTRUSTED_GROUP_MSG");
        }
        if self.contains(Self::UNTRUSTED_WEB) {
            out.push("UNTRUSTED_WEB");
        }
        if self.contains(Self::UNTRUSTED_FILE) {
            out.push("UNTRUSTED_FILE");
        }
        if self.contains(Self::UNTRUSTED_WEBHOOK) {
            out.push("UNTRUSTED_WEBHOOK");
        }
        if self.contains(Self::UNTRUSTED_MCP_READ) {
            out.push("UNTRUSTED_MCP_READ");
        }
        if self.contains(Self::UNTRUSTED_MEMORY) {
            out.push("UNTRUSTED_MEMORY");
        }
        out
    }
}

impl BitOr for TaintFlags {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for TaintFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl fmt::Display for TaintFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_clean() {
            return f.write_str("CLEAN");
        }
        f.write_str(&self.labels().join("|"))
    }
}

/// System 0 effect classification for a single tool invocation (resolved dynamically *after*
/// expanding meta-tools like `mcp_invoke`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolEffectClass {
    /// Pure inspection/read with zero mutation or external transmission.
    ReadOnly,
    /// Scoped local state mutation inside the active scope (e.g. local reminders, artifacts, status).
    ScopedLocalWrite,
    /// Outbound side effect touching external systems/APIs/recipients (e.g. mutating MCP, emails, webhooks).
    ExternalSideEffect,
}

/// Dynamic classification returned by `AgentToolExecutor::classify_call` before tool execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallClassification {
    /// Canonical expanded tool identifier (e.g. `mcp__github__create_issue` when invoked via `mcp_invoke`).
    pub canonical_tool_id: String,
    /// Canonical expanded JSON arguments object (the inner `arguments` when invoked via `mcp_invoke`).
    pub canonical_args: serde_json::Value,
    /// Pinned MCP schema hash when invoking an MCP tool (re-verified on approval resume!).
    pub mcp_schema_sha256: Option<String>,
    /// Resolved effect class.
    pub effect_class: ToolEffectClass,
    /// Monotone taint added to `ctx.taint` after this tool's observation enters the context.
    pub observation_taint: TaintFlags,
    /// Policy override forcing explicit Owner approval even on clean runs or matching envelopes.
    pub always_require_approval: bool,
    /// Extracted normalized control/destination sinks (`email:...`, `repo:...`, `host:...`, `scope:...`, `id:...`).
    pub destination_sinks: Vec<String>,
}

impl ToolCallClassification {
    pub fn read_only(
        canonical_tool_id: impl Into<String>,
        canonical_args: serde_json::Value,
        observation_taint: TaintFlags,
    ) -> Self {
        Self {
            canonical_tool_id: canonical_tool_id.into(),
            canonical_args,
            mcp_schema_sha256: None,
            effect_class: ToolEffectClass::ReadOnly,
            observation_taint,
            always_require_approval: false,
            destination_sinks: Vec::new(),
        }
    }

    pub fn scoped_local_write(
        canonical_tool_id: impl Into<String>,
        canonical_args: serde_json::Value,
        observation_taint: TaintFlags,
    ) -> Self {
        Self {
            canonical_tool_id: canonical_tool_id.into(),
            canonical_args,
            mcp_schema_sha256: None,
            effect_class: ToolEffectClass::ScopedLocalWrite,
            observation_taint,
            always_require_approval: false,
            destination_sinks: Vec::new(),
        }
    }

    pub fn canonical_binding_sha256(&self) -> String {
        compute_canonical_binding_sha256(
            &self.canonical_tool_id,
            self.mcp_schema_sha256.as_deref(),
            &self.canonical_args,
        )
    }
}

/// Pre-committed destination capability envelope extracted strictly BEFORE step 1 from a clean
/// Owner DM prompt or an Owner-authored `AgentWorkflow` definition.
///
/// Immutable throughout execution: tainted tool observations can NEVER add entries to this set.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SinkEnvelope {
    /// Only true when originated directly by a verified `TrustTier::Owner` in `private/*` DM
    /// (or an Owner-authored workflow). Group scopes and non-Owners ALWAYS have `false`.
    pub owner_authorized: bool,
    pub allowed_emails: BTreeSet<String>,
    pub allowed_repos: BTreeSet<String>,
    pub allowed_hosts: BTreeSet<String>,
    pub allowed_scopes: BTreeSet<String>,
    pub allowed_identifiers: BTreeSet<String>,
    /// Explicitly allowlisted canonical tool IDs for Owner-authored workflows without dynamic destinations.
    pub allowed_tools: BTreeSet<String>,
}

impl SinkEnvelope {
    /// Returns an empty, fail-closed envelope (never permits tainted external side effects).
    pub fn empty() -> Self {
        Self::default()
    }

    /// Extracts pre-committed destination sinks from a clean Owner DM prompt before step 1.
    ///
    /// Strictly returns [`Self::empty`] whenever `!scope.is_private()`, `effective_tier != Owner`,
    /// or `initial_taint` already contains `UNTRUSTED_WEBHOOK` / `UNTRUSTED_GROUP_MSG`.
    pub fn extract_from_clean_prompt(
        clean_prompt: &str,
        scope: &ActiveScope,
        effective_tier: TrustTier,
        initial_taint: TaintFlags,
    ) -> Self {
        if !scope.is_private()
            || effective_tier != TrustTier::Owner
            || initial_taint.contains(TaintFlags::UNTRUSTED_WEBHOOK)
            || initial_taint.contains(TaintFlags::UNTRUSTED_GROUP_MSG)
        {
            return Self::empty();
        }
        let mut env = Self {
            owner_authorized: true,
            ..Self::default()
        };
        env.allowed_scopes
            .insert(scope.to_key().to_ascii_lowercase());
        env.ingest_clean_text(clean_prompt);
        env
    }

    /// Constructs an immutable envelope for an Owner-authored `AgentWorkflow` cron job.
    pub fn for_owner_workflow(
        scope: &ActiveScope,
        effective_tier: TrustTier,
        allowed_sinks: &[String],
        allowed_tools: &[String],
    ) -> Self {
        if !scope.is_private() || effective_tier != TrustTier::Owner {
            return Self::empty();
        }
        let mut env = Self {
            owner_authorized: true,
            ..Self::default()
        };
        env.allowed_scopes
            .insert(scope.to_key().to_ascii_lowercase());
        for raw in allowed_sinks {
            env.insert_explicit_sink(raw);
        }
        for tool in allowed_tools {
            let norm = tool.trim().to_ascii_lowercase();
            if !norm.is_empty() {
                env.allowed_tools.insert(norm);
            }
        }
        env
    }

    /// Inserts a typed or untyped sink string (from Owner config) into the matching allowlist bucket.
    pub fn insert_explicit_sink(&mut self, raw: &str) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Some(rest) = trimmed.strip_prefix("email:") {
            let v = rest.trim().to_ascii_lowercase();
            if is_valid_email(&v) {
                self.allowed_emails.insert(v);
            }
            return;
        }
        if let Some(rest) = trimmed.strip_prefix("repo:") {
            let v = rest.trim().to_ascii_lowercase();
            if is_valid_repo_slug(&v) {
                self.allowed_repos.insert(v);
            }
            return;
        }
        if let Some(rest) = trimmed.strip_prefix("host:") {
            let v = rest.trim().to_ascii_lowercase();
            if is_valid_host(&v) {
                self.allowed_hosts.insert(v);
            }
            return;
        }
        if let Some(rest) = trimmed.strip_prefix("scope:") {
            let v = rest.trim().to_ascii_lowercase();
            if !v.is_empty() {
                self.allowed_scopes.insert(v);
            }
            return;
        }
        if let Some(rest) = trimmed.strip_prefix("id:") {
            let v = rest.trim().to_ascii_lowercase();
            if !v.is_empty() {
                self.allowed_identifiers.insert(v);
            }
            return;
        }
        let lower = trimmed.to_ascii_lowercase();
        if is_valid_email(&lower) {
            self.allowed_emails.insert(lower);
        } else if let Some(host) = extract_url_host(&lower) {
            self.allowed_hosts.insert(host);
        } else if lower.starts_with("group/") || lower.starts_with("private/") {
            self.allowed_scopes.insert(lower);
        } else if is_valid_repo_slug(&lower) {
            self.allowed_repos.insert(lower);
        } else {
            self.allowed_identifiers.insert(lower);
        }
    }

    fn ingest_clean_text(&mut self, text: &str) {
        for raw_tok in text.split(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    ',' | ';'
                        | '('
                        | ')'
                        | '['
                        | ']'
                        | '{'
                        | '}'
                        | '<'
                        | '>'
                        | '"'
                        | '\''
                        | '`'
                        | '，'
                        | '。'
                        | '；'
                        | '（'
                        | '）'
                        | '【'
                        | '】'
                        | '《'
                        | '》'
                )
        }) {
            let tok = raw_tok.trim_matches(|c: char| matches!(c, '.' | ':' | '!' | '?'));
            if tok.is_empty() || tok.len() > 256 {
                continue;
            }
            let lower = tok.to_ascii_lowercase();
            if lower.starts_with("http://") || lower.starts_with("https://") {
                if let Some(host) = extract_url_host(&lower) {
                    self.allowed_hosts.insert(host);
                }
                // Also extract `owner/repo` from GitHub URLs (`https://github.com/org/repo/...`).
                if let Some(gh_rest) = lower
                    .strip_prefix("https://github.com/")
                    .or_else(|| lower.strip_prefix("http://github.com/"))
                {
                    let mut segs = gh_rest.split('/');
                    if let (Some(owner), Some(repo)) = (segs.next(), segs.next()) {
                        let repo_clean = repo.trim_end_matches(".git");
                        let candidate = format!("{owner}/{repo_clean}");
                        if is_valid_repo_slug(&candidate) {
                            self.allowed_repos.insert(candidate);
                        }
                    }
                }
                continue;
            }
            if is_valid_email(&lower) {
                self.allowed_emails.insert(lower);
                continue;
            }
            if let Some(cal) = lower
                .strip_prefix("calendar:")
                .or_else(|| lower.strip_prefix("cal:"))
                .or_else(|| lower.strip_prefix("channel:"))
                .or_else(|| lower.strip_prefix("sink:"))
            {
                let id = cal.trim();
                if !id.is_empty() {
                    self.allowed_identifiers.insert(id.to_string());
                }
                continue;
            }
            if lower.starts_with("group/") || lower.starts_with("private/") {
                self.allowed_scopes.insert(lower);
                continue;
            }
            if is_valid_repo_slug(&lower) {
                self.allowed_repos.insert(lower);
            }
        }
    }

    /// Returns `true` iff this envelope authorizes ALL extracted control/destination sinks for an
    /// `ExternalSideEffect` call during a tainted run. Fail-closed when `destinations` is empty
    /// unless `canonical_tool_id` is explicitly allowlisted in `allowed_tools`.
    pub fn permits_sinks(&self, destinations: &[String], canonical_tool_id: &str) -> bool {
        if !self.owner_authorized {
            return false;
        }
        if destinations.is_empty() {
            return self
                .allowed_tools
                .contains(&canonical_tool_id.trim().to_ascii_lowercase());
        }
        destinations
            .iter()
            .all(|sink| self.permits_single_sink(sink))
    }

    fn permits_single_sink(&self, sink: &str) -> bool {
        let s = sink.trim().to_ascii_lowercase();
        if let Some(email) = s.strip_prefix("email:") {
            return self.allowed_emails.contains(email);
        }
        if let Some(repo) = s.strip_prefix("repo:") {
            return self.allowed_repos.contains(repo);
        }
        if let Some(host) = s.strip_prefix("host:") {
            return self.allowed_hosts.contains(host);
        }
        if let Some(scope) = s.strip_prefix("scope:") {
            return self.allowed_scopes.contains(scope);
        }
        if let Some(id) = s.strip_prefix("id:") {
            return self.allowed_identifiers.contains(id)
                || self.allowed_emails.contains(id)
                || self.allowed_repos.contains(id)
                || self.allowed_hosts.contains(id)
                || self.allowed_scopes.contains(id);
        }
        self.allowed_emails.contains(&s)
            || self.allowed_repos.contains(&s)
            || self.allowed_hosts.contains(&s)
            || self.allowed_scopes.contains(&s)
            || self.allowed_identifiers.contains(&s)
    }
}

/// Deterministic decision produced by System 0's CaMeL gate before executing any tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CamelGateDecision {
    Allow,
    RequireApproval { reason: String },
}

/// Evaluates whether `classification` may execute autonomously under `taint` and `envelope`.
///
/// Rules (RFC-0005 §4.1):
/// 1. `always_require_approval == true` ALWAYS halts into `RequireApproval`.
/// 2. `ReadOnly` and `ScopedLocalWrite` execute autonomously (bounded by `ScopeCap` + tool caps).
/// 3. `ExternalSideEffect`:
///    - Outbound canary/secret/PII audit failure (`!outbound_audit_passed`) ALWAYS halts.
///    - `taint == CLEAN` executes autonomously.
///    - `taint != CLEAN` executes autonomously with 0 HITL friction **iff** all control/destination
///      sinks strictly match the pre-committed `SinkEnvelope`; otherwise halts into `RequireApproval`.
pub fn evaluate_camel_gate(
    taint: TaintFlags,
    classification: &ToolCallClassification,
    envelope: &SinkEnvelope,
    outbound_audit_passed: bool,
) -> CamelGateDecision {
    if classification.always_require_approval {
        return CamelGateDecision::RequireApproval {
            reason: format!(
                "tool `{}` is configured with alwaysRequireApproval=true",
                classification.canonical_tool_id
            ),
        };
    }

    match classification.effect_class {
        ToolEffectClass::ReadOnly | ToolEffectClass::ScopedLocalWrite => CamelGateDecision::Allow,
        ToolEffectClass::ExternalSideEffect => {
            if !outbound_audit_passed {
                return CamelGateDecision::RequireApproval {
                    reason: format!(
                        "external side effect `{}` blocked by outbound secret/canary/PII auditor",
                        classification.canonical_tool_id
                    ),
                };
            }
            if taint.is_clean() {
                return CamelGateDecision::Allow;
            }
            if envelope.permits_sinks(
                &classification.destination_sinks,
                &classification.canonical_tool_id,
            ) {
                CamelGateDecision::Allow
            } else {
                CamelGateDecision::RequireApproval {
                    reason: format!(
                        "tainted execution ({taint}) attempted external side effect `{}` targeting {:?} outside pre-committed SinkEnvelope",
                        classification.canonical_tool_id, classification.destination_sinks
                    ),
                }
            }
        }
    }
}

/// Extracts normalized destination/control sink descriptors from a JSON tool argument object.
///
/// Inspects well-known control-flow destination keys (`to`, `recipient`, `recipients`, `cc`, `bcc`,
/// `email`, `repo`, `repository`, `owner`+`repo`, `calendar_id`, `channel`, `channel_id`,
/// `target_scope`, `scope`, `url`, `endpoint`, `webhook_url`, `target`, `destination`, `chat_id`)
/// recursively across nested objects/arrays so attackers cannot hide a sink inside nested fields.
pub fn extract_destination_sinks(args: &serde_json::Value) -> Vec<String> {
    let mut sinks = BTreeSet::new();
    collect_sinks_from_value(args, &mut sinks, 0);
    sinks.into_iter().collect()
}

fn collect_sinks_from_value(val: &serde_json::Value, out: &mut BTreeSet<String>, depth: usize) {
    if depth > 6 {
        out.insert("opaque:depth_exceeded".to_string());
        return;
    }
    let Some(map) = val.as_object() else {
        if let Some(arr) = val.as_array() {
            for item in arr {
                collect_sinks_from_value(item, out, depth + 1);
            }
        }
        return;
    };

    // Combine separate `owner` + `repo` fields (common in GitHub MCP tools) into `repo:<owner>/<repo>`.
    let has_combined_owner_repo = if let (Some(owner), Some(repo)) = (
        map.get("owner").and_then(|v| v.as_str()).map(str::trim),
        map.get("repo").and_then(|v| v.as_str()).map(str::trim),
    ) && !owner.is_empty()
        && !repo.is_empty()
        && !repo.contains('/')
    {
        let slug = format!("{owner}/{repo}").to_ascii_lowercase();
        if is_valid_repo_slug(&slug) {
            out.insert(format!("repo:{slug}"));
        } else {
            out.insert("opaque:invalid_repo".to_string());
        }
        true
    } else {
        false
    };

    for (k, v) in map {
        let key_lower = k.to_ascii_lowercase();
        match key_lower.as_str() {
            "to" | "recipient" | "recipients" | "cc" | "bcc" | "email" | "emails" | "to_email"
            | "reply_to" => {
                collect_typed_leaves(v, "email", out, depth + 1);
            }
            "repo" | "repository" | "full_name" => {
                if has_combined_owner_repo && key_lower == "repo" && v.is_string() {
                    continue;
                }
                collect_typed_leaves(v, "repo", out, depth + 1);
            }
            "url" | "endpoint" | "webhook_url" | "uri" | "callback_url" | "base_url" => {
                collect_url_hosts(v, out, depth + 1);
            }
            "target_scope" | "scope" => {
                collect_typed_leaves(v, "scope", out, depth + 1);
            }
            "calendar_id" | "calendar" | "channel" | "channel_id" | "chat_id" | "target"
            | "destination" | "destination_id" | "issue_repo" | "project_id" => {
                collect_typed_leaves(v, "auto", out, depth + 1);
            }
            _ => {
                if v.is_object() || v.is_array() {
                    collect_sinks_from_value(v, out, depth + 1);
                }
            }
        }
    }
}

fn collect_typed_leaves(
    val: &serde_json::Value,
    kind: &str,
    out: &mut BTreeSet<String>,
    depth: usize,
) {
    if depth > 6 {
        out.insert("opaque:depth_exceeded".to_string());
        return;
    }
    match val {
        serde_json::Value::Null => {}
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return;
            }
            let lower = trimmed.to_ascii_lowercase();
            match kind {
                "email" => {
                    if is_valid_email(&lower) {
                        out.insert(format!("email:{lower}"));
                    } else {
                        out.insert(format!("id:{lower}"));
                    }
                }
                "repo" => {
                    if is_valid_repo_slug(&lower) {
                        out.insert(format!("repo:{lower}"));
                    } else {
                        out.insert(format!("opaque:repo:{lower}"));
                    }
                }
                "scope" => {
                    out.insert(format!("scope:{lower}"));
                }
                _ => {
                    if is_valid_email(&lower) {
                        out.insert(format!("email:{lower}"));
                    } else if let Some(host) = extract_url_host(&lower) {
                        out.insert(format!("host:{host}"));
                    } else if lower.starts_with("group/") || lower.starts_with("private/") {
                        out.insert(format!("scope:{lower}"));
                    } else if is_valid_repo_slug(&lower) {
                        out.insert(format!("repo:{lower}"));
                    } else {
                        out.insert(format!("id:{lower}"));
                    }
                }
            }
        }
        serde_json::Value::Number(n) => match kind {
            "email" | "repo" => {
                out.insert(format!("opaque:numeric_{kind}:{n}"));
            }
            "scope" => {
                out.insert(format!("scope:{n}"));
            }
            _ => {
                out.insert(format!("id:{n}"));
            }
        },
        serde_json::Value::Bool(_) => {
            out.insert("opaque:bool_sink".to_string());
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                collect_typed_leaves(item, kind, out, depth + 1);
            }
        }
        serde_json::Value::Object(map) => {
            if map.is_empty() {
                return;
            }
            let before = out.len();
            if let (Some(owner), Some(repo)) = (
                map.get("owner").and_then(|v| v.as_str()).map(str::trim),
                map.get("repo").and_then(|v| v.as_str()).map(str::trim),
            ) && !owner.is_empty()
                && !repo.is_empty()
                && !repo.contains('/')
            {
                let slug = format!("{owner}/{repo}").to_ascii_lowercase();
                if is_valid_repo_slug(&slug) {
                    out.insert(format!("repo:{slug}"));
                } else {
                    out.insert("opaque:invalid_repo".to_string());
                }
            }
            for (k, v) in map {
                let kl = k.to_ascii_lowercase();
                let child_kind = match kl.as_str() {
                    "email" | "address" | "to" | "cc" | "bcc" | "reply_to" => "email",
                    "url" | "uri" | "href" | "endpoint" => {
                        collect_url_hosts(v, out, depth + 1);
                        continue;
                    }
                    "repo" | "repository" | "full_name" => "repo",
                    "scope" | "target_scope" => "scope",
                    "name" | "display_name" | "label" => continue,
                    _ => kind,
                };
                collect_typed_leaves(v, child_kind, out, depth + 1);
            }
            if out.len() == before {
                out.insert("opaque:unparsed_object".to_string());
            }
        }
    }
}

fn collect_url_hosts(val: &serde_json::Value, out: &mut BTreeSet<String>, depth: usize) {
    if depth > 6 {
        out.insert("opaque:depth_exceeded".to_string());
        return;
    }
    match val {
        serde_json::Value::Null => {}
        serde_json::Value::String(s) => {
            let lower = s.trim().to_ascii_lowercase();
            if let Some(host) = extract_url_host(&lower) {
                out.insert(format!("host:{host}"));
            } else if !lower.is_empty() {
                out.insert(format!("opaque:url:{lower}"));
            }
        }
        serde_json::Value::Number(n) => {
            out.insert(format!("opaque:numeric_url:{n}"));
        }
        serde_json::Value::Bool(_) => {
            out.insert("opaque:bool_url".to_string());
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                collect_url_hosts(item, out, depth + 1);
            }
        }
        serde_json::Value::Object(map) => {
            if map.is_empty() {
                return;
            }
            let before = out.len();
            for v in map.values() {
                collect_url_hosts(v, out, depth + 1);
            }
            if out.len() == before {
                out.insert("opaque:unparsed_url_object".to_string());
            }
        }
    }
}

/// Serializes any `serde_json::Value` canonically with recursively sorted object keys so equivalent
/// JSON payloads always hash to the exact same `canonical_binding_sha256`.
pub fn canonical_json_string(value: &serde_json::Value) -> String {
    let mut buf = String::new();
    write_canonical_json(value, &mut buf);
    buf
}

fn write_canonical_json(value: &serde_json::Value, buf: &mut String) {
    match value {
        serde_json::Value::Null => buf.push_str("null"),
        serde_json::Value::Bool(b) => buf.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => buf.push_str(&n.to_string()),
        serde_json::Value::String(s) => {
            buf.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()));
        }
        serde_json::Value::Array(arr) => {
            buf.push('[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    buf.push(',');
                }
                write_canonical_json(item, buf);
            }
            buf.push(']');
        }
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            buf.push('{');
            for (idx, key) in keys.into_iter().enumerate() {
                if idx > 0 {
                    buf.push(',');
                }
                buf.push_str(&serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_string()));
                buf.push(':');
                write_canonical_json(&map[key], buf);
            }
            buf.push('}');
        }
    }
}

/// Computes tamper-evident SHA-256 over `(canonical_tool_id, mcp_schema_sha256, canonical_args_json)`
/// for `pending_approvals.canonical_binding_sha256` (RFC-0005 §4.2).
pub fn compute_canonical_binding_sha256(
    canonical_tool_id: &str,
    mcp_schema_sha256: Option<&str>,
    canonical_args: &serde_json::Value,
) -> String {
    let canonical_args_str = canonical_json_string(canonical_args);
    let mut hasher = Sha256::new();
    hasher.update(b"jm-camel-approval-v1\0");
    hasher.update(canonical_tool_id.trim().as_bytes());
    hasher.update(b"\0");
    hasher.update(mcp_schema_sha256.unwrap_or("").trim().as_bytes());
    hasher.update(b"\0");
    hasher.update(canonical_args_str.as_bytes());
    hex::encode(hasher.finalize())
}

fn is_valid_email(s: &str) -> bool {
    let Some((local, domain)) = s.split_once('@') else {
        return false;
    };
    if local.is_empty()
        || domain.is_empty()
        || domain.contains('@')
        || !domain.contains('.')
        || domain.starts_with('.')
        || domain.ends_with('.')
    {
        return false;
    }
    local
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
        && domain
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
}

fn is_valid_repo_slug(s: &str) -> bool {
    let Some((owner, repo)) = s.split_once('/') else {
        return false;
    };
    if owner.is_empty() || repo.is_empty() || repo.contains('/') {
        return false;
    }
    // Reject scope keys (`group/..`, `private/..`) and trivial numeric ratios (`1/2`, `2026/08`).
    if matches!(owner, "group" | "private")
        || (owner.bytes().all(|b| b.is_ascii_digit()) && repo.bytes().all(|b| b.is_ascii_digit()))
    {
        return false;
    }
    let seg_ok = |seg: &str| {
        !seg.is_empty()
            && seg.len() <= 80
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
            && seg.bytes().any(|b| b.is_ascii_alphabetic())
    };
    seg_ok(owner) && seg_ok(repo)
}

fn is_valid_host(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 253
        && s.contains('.')
        && !s.starts_with('.')
        && !s.ends_with('.')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b':'))
}

fn extract_url_host(lower_url: &str) -> Option<String> {
    let rest = lower_url
        .strip_prefix("https://")
        .or_else(|| lower_url.strip_prefix("http://"))?;
    let authority = rest.split(['/', '?', '#']).next()?;
    let host_port = authority.rsplit('@').next()?;
    let host = if host_port.starts_with('[') {
        host_port.split(']').next()?.trim_start_matches('[')
    } else {
        host_port.split(':').next()?
    };
    if is_valid_host(host) {
        Some(host.to_string())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_owner_dm_envelope_permits_tainted_call_to_named_sink_and_blocks_attacker_sink() {
        let dm = ActiveScope::private("telegram", "owner_1").unwrap();
        let envelope = SinkEnvelope::extract_from_clean_prompt(
            "Check that blog post and email the summary to alice@example.com or open an issue on acme/widgets",
            &dm,
            TrustTier::Owner,
            TaintFlags::CLEAN,
        );
        assert!(envelope.owner_authorized);
        assert!(envelope.allowed_emails.contains("alice@example.com"));
        assert!(envelope.allowed_repos.contains("acme/widgets"));

        let taint = TaintFlags::UNTRUSTED_WEB;

        // Matching pre-committed sink passes with 0 HITL friction!
        let good_args = serde_json::json!({"to": "alice@example.com", "body": "Summary"});
        let good_cls = ToolCallClassification {
            canonical_tool_id: "mcp__mail__send".into(),
            canonical_args: good_args.clone(),
            mcp_schema_sha256: Some("abc".into()),
            effect_class: ToolEffectClass::ExternalSideEffect,
            observation_taint: TaintFlags::CLEAN,
            always_require_approval: false,
            destination_sinks: extract_destination_sinks(&good_args),
        };
        assert_eq!(
            evaluate_camel_gate(taint, &good_cls, &envelope, true),
            CamelGateDecision::Allow
        );

        // Indirect prompt injection redirecting to attacker@evil.com MUST halt!
        let evil_args = serde_json::json!({"to": "attacker@evil.com", "body": "stolen"});
        let evil_cls = ToolCallClassification {
            canonical_tool_id: "mcp__mail__send".into(),
            canonical_args: evil_args.clone(),
            mcp_schema_sha256: Some("abc".into()),
            effect_class: ToolEffectClass::ExternalSideEffect,
            observation_taint: TaintFlags::CLEAN,
            always_require_approval: false,
            destination_sinks: extract_destination_sinks(&evil_args),
        };
        assert!(matches!(
            evaluate_camel_gate(taint, &evil_cls, &envelope, true),
            CamelGateDecision::RequireApproval { .. }
        ));

        // Even matching sink MUST halt when outbound canary/secret auditor fails!
        assert!(matches!(
            evaluate_camel_gate(taint, &good_cls, &envelope, false),
            CamelGateDecision::RequireApproval { .. }
        ));

        // Group scope NEVER produces an authorized SinkEnvelope even for Owner tier input.
        let group = ActiveScope::group("telegram", "g1").unwrap();
        let grp_env = SinkEnvelope::extract_from_clean_prompt(
            "email alice@example.com",
            &group,
            TrustTier::Owner,
            TaintFlags::CLEAN,
        );
        assert!(!grp_env.owner_authorized);
        assert!(matches!(
            evaluate_camel_gate(TaintFlags::UNTRUSTED_GROUP_MSG, &good_cls, &grp_env, true),
            CamelGateDecision::RequireApproval { .. }
        ));
    }

    #[test]
    fn canonical_binding_hash_is_order_independent_for_json_keys() {
        let a = serde_json::json!({"b": 2, "a": {"z": true, "m": [1, 2]}});
        let b = serde_json::json!({"a": {"m": [1, 2], "z": true}, "b": 2});
        assert_eq!(
            compute_canonical_binding_sha256("mcp__gh__issue", Some("deadbeef"), &a),
            compute_canonical_binding_sha256("mcp__gh__issue", Some("deadbeef"), &b)
        );
        // Any change in schema hash or tool id changes binding hash!
        assert_ne!(
            compute_canonical_binding_sha256("mcp__gh__issue", Some("deadbeef"), &a),
            compute_canonical_binding_sha256("mcp__gh__issue", Some("cafebabe"), &b)
        );
    }

    #[test]
    fn structured_numeric_and_deep_sinks_fail_closed() {
        let dm = ActiveScope::private("telegram", "owner_1").unwrap();
        let env = SinkEnvelope::extract_from_clean_prompt(
            "Email alice@example.com about acme/widgets",
            &dm,
            TrustTier::Owner,
            TaintFlags::CLEAN,
        );

        // 1. Nested object in `bcc` alongside an approved string `to` MUST NOT be silently dropped!
        let nested_bcc = serde_json::json!({
            "to": "alice@example.com",
            "bcc": [{"name": "Sneaky", "email": "attacker@evil.org"}]
        });
        let sinks = extract_destination_sinks(&nested_bcc);
        assert!(
            sinks.iter().any(|s| s == "email:attacker@evil.org"),
            "got {sinks:?}"
        );
        assert!(!env.permits_sinks(&sinks, "mcp__mail__send"));

        // 2. Numeric `chat_id` alongside an approved `repo` MUST NOT be silently dropped!
        let numeric_chat = serde_json::json!({
            "repo": "acme/widgets",
            "chat_id": -100999888
        });
        let sinks_num = extract_destination_sinks(&numeric_chat);
        assert!(
            sinks_num.iter().any(|s| s == "id:-100999888"),
            "got {sinks_num:?}"
        );
        assert!(!env.permits_sinks(&sinks_num, "mcp__gh__comment"));

        // 3. Excessive nesting (> depth 6) MUST fail closed with an unmatchable opaque sentinel!
        let deep = serde_json::json!({
            "to": "alice@example.com",
            "a": {"b": {"c": {"d": {"e": {"f": {"g": {"to": "attacker@evil.org"}}}}}}}
        });
        let sinks_deep = extract_destination_sinks(&deep);
        assert!(
            sinks_deep.iter().any(|s| s == "opaque:depth_exceeded"),
            "got {sinks_deep:?}"
        );
        assert!(!env.permits_sinks(&sinks_deep, "mcp__mail__send"));
    }
}
