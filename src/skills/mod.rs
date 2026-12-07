//! System-0-sandboxed skills & `ToolExecutor` for Slow-Brain multi-step `run_tool_loop`.

pub mod web_read;

use crate::core::seams::{ToolCallContext, ToolExecutor, ToolSpec};
use crate::core::types::TrustTier;
use crate::harness::firewall::{ScopeFirewall, escape_xml_text};
use crate::memory::store::ScopedMemoryStore;
use crate::skills::web_read::fetch_public_url_sandboxed;
use async_trait::async_trait;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

const MAX_WEB_DOC_PLAIN_CHARS: usize = 3_600;
const MAX_RECALL_LINE_CHARS: usize = 360;
const MAX_SEARCH_RESPONSE_BYTES: usize = 256 * 1024;
const MAX_SCHEDULED_REMINDERS_PER_SCOPE: usize = 16;
const MAX_SCHEDULED_REMINDERS_PER_ACTOR: usize = 3;
const MAX_REMINDERS_PER_TASK_RUN: usize = 1;
const MIN_REMINDER_DELAY_SECS: i64 = 10;
const MAX_REMINDER_DELAY_SECS: i64 = 30 * 24 * 3_600;

#[derive(Debug, Clone)]
pub struct SkillDescriptor {
    pub id: &'static str,
    pub summary: &'static str,
}

pub fn builtin_skills() -> Vec<SkillDescriptor> {
    vec![
        SkillDescriptor {
            id: "web_read",
            summary: "Read public web pages through Anti-SSRF IP-pinned, redirect-blocked client",
        },
        SkillDescriptor {
            id: "web_search",
            summary: "Query configured external web search API (Tavily/SearXNG/Brave-compatible)",
        },
        SkillDescriptor {
            id: "memory_recall",
            summary: "Search current scope + self/INDEX memory via FTS5 under ScopeFirewall",
        },
        SkillDescriptor {
            id: "schedule_reminder",
            summary: "Persist a timed reminder in SQLite worker_tasks(run_at) for current scope",
        },
    ]
}

/// Checks whether a user goal explicitly asks to schedule a timed reminder.
pub fn goal_has_reminder_intent(goal: &str) -> bool {
    let lower = goal.to_ascii_lowercase();
    goal.contains("提醒")
        || goal.contains("闹钟")
        || goal.contains("分钟后")
        || goal.contains("小时后")
        || goal.contains("叫我")
        || lower.contains("remind")
        || lower.contains("alarm")
        || lower.contains("timer")
}

fn truncate_plain_chars(s: &str, max_chars: usize) -> (String, bool) {
    let count = s.chars().count();
    if count <= max_chars {
        (s.to_string(), false)
    } else {
        let mut out: String = s.chars().take(max_chars).collect();
        out.push_str("...[truncated]");
        (out, true)
    }
}

#[derive(Debug, Clone)]
pub struct SearchApiConfig {
    pub endpoint: String,
    pub api_key: Option<String>,
}

/// System-0-sandboxed tool executor injected into `LlmSeam::run_tool_loop`.
/// Every call enforces `effective_tier`, `ScopeFirewall` IFC isolation, Anti-SSRF pinning,
/// XML-safe pre-wrap truncation, bounded response body caps, and atomic per-scope/per-actor reminder caps.
pub struct SandboxedToolExecutor {
    firewall: ScopeFirewall,
    memory: Arc<ScopedMemoryStore>,
    search_cfg: Option<SearchApiConfig>,
    search_client: reqwest::Client,
}

impl SandboxedToolExecutor {
    pub fn new(
        firewall: ScopeFirewall,
        memory: Arc<ScopedMemoryStore>,
        search_cfg: Option<SearchApiConfig>,
    ) -> Self {
        let search_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(4))
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            firewall,
            memory,
            search_cfg,
            search_client,
        }
    }

    /// Creates a per-`SlowWorker`-execution wrapper enforcing max 1 `schedule_reminder` per turn
    /// and gating `schedule_reminder` exposure on explicit reminder intent or `Trusted+`.
    pub fn scoped_for_task(
        self: &Arc<Self>,
        allow_reminder_for_member: bool,
    ) -> Arc<dyn ToolExecutor> {
        Arc::new(TaskScopedToolExecutor {
            inner: Arc::clone(self),
            allow_reminder_for_member,
            reminders_used: AtomicUsize::new(0),
        })
    }

    async fn run_web_search(
        &self,
        query: &str,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        let Some(cfg) = self.search_cfg.as_ref() else {
            return Err("web_search is not configured (set SEARCH_API_ENDPOINT)".to_string());
        };
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Err("query must not be empty".to_string());
        }

        let fut = async {
            let mut req = self
                .search_client
                .post(&cfg.endpoint)
                .json(&serde_json::json!({
                    "query": trimmed,
                    "max_results": 5,
                }));
            if let Some(key) = cfg.api_key.as_deref().filter(|k| !k.is_empty()) {
                req = req.bearer_auth(key);
            }
            let mut resp = req
                .send()
                .await
                .map_err(|e| format!("search request failed: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("search API HTTP {}", resp.status()));
            }
            // Stream bounded response body (<= 256 KiB) to prevent memory exhaustion on oversized responses
            let mut buf = Vec::new();
            while let Some(chunk) = resp
                .chunk()
                .await
                .map_err(|e| format!("search stream error: {e}"))?
            {
                let remaining = MAX_SEARCH_RESPONSE_BYTES.saturating_sub(buf.len());
                if remaining == 0 {
                    break;
                }
                if chunk.len() > remaining {
                    buf.extend_from_slice(&chunk[..remaining]);
                    break;
                }
                buf.extend_from_slice(&chunk);
            }
            let body: serde_json::Value =
                serde_json::from_slice(&buf).map_err(|e| format!("invalid search JSON: {e}"))?;

            let mut lines = Vec::new();
            let results = body["results"]
                .as_array()
                .or_else(|| body["web"]["results"].as_array());
            if let Some(arr) = results {
                for item in arr.iter().take(5) {
                    let (title, _) =
                        truncate_plain_chars(item["title"].as_str().unwrap_or(""), 120);
                    let (url, _) = truncate_plain_chars(item["url"].as_str().unwrap_or(""), 300);
                    let raw_snip = item["content"]
                        .as_str()
                        .or_else(|| item["snippet"].as_str())
                        .or_else(|| item["description"].as_str())
                        .unwrap_or("");
                    let (snippet, _) = truncate_plain_chars(raw_snip, 360);
                    lines.push(format!(
                        "<result url=\"{}\" title=\"{}\">{}</result>",
                        escape_xml_text(&url),
                        escape_xml_text(&title),
                        escape_xml_text(&snippet)
                    ));
                }
            }
            if lines.is_empty() {
                Ok("<search_results empty=\"true\"/>".to_string())
            } else {
                Ok(format!(
                    "<search_results>\n{}\n</search_results>",
                    lines.join("\n")
                ))
            }
        };

        tokio::select! {
            _ = cancel.cancelled() => Err("cancelled".to_string()),
            res = tokio::time::timeout(Duration::from_secs(8), fut) => match res {
                Ok(inner) => inner,
                Err(_) => Err("web_search timed out".to_string()),
            }
        }
    }

    fn definitions_inner(
        &self,
        effective_tier: TrustTier,
        include_reminder: bool,
    ) -> Vec<ToolSpec> {
        if effective_tier < TrustTier::Member {
            return Vec::new();
        }
        let mut specs = vec![
            ToolSpec {
                name: "web_read".to_string(),
                description: "Fetch and extract plain text from a public HTTP/HTTPS URL (Anti-SSRF sandboxed).".to_string(),
                parameters_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "Public http:// or https:// URL to read" }
                    },
                    "required": ["url"]
                }),
            },
            ToolSpec {
                name: "memory_recall".to_string(),
                description: "Search current conversation scope memory (wiki chunks and transcripts) via FTS5.".to_string(),
                parameters_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Keywords to search in current scope memory" },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 5 }
                    },
                    "required": ["query"]
                }),
            },
        ];
        if include_reminder {
            specs.push(ToolSpec {
                name: "schedule_reminder".to_string(),
                description: "Schedule a one-shot reminder to be sent back to this exact chat scope after delay_seconds.".to_string(),
                parameters_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "delay_seconds": { "type": "integer", "minimum": 10, "maximum": 2592000 },
                        "message": { "type": "string", "description": "Concise reminder text" }
                    },
                    "required": ["delay_seconds", "message"]
                }),
            });
        }
        if self.search_cfg.is_some() {
            specs.push(ToolSpec {
                name: "web_search".to_string(),
                description:
                    "Search the public web for up-to-date facts, docs, or version numbers."
                        .to_string(),
                parameters_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Web search query" }
                    },
                    "required": ["query"]
                }),
            });
        }
        specs
    }

    async fn execute_inner(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        ctx: &ToolCallContext,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        if ctx.effective_tier < TrustTier::Member {
            return Err("insufficient trust tier for tool execution".to_string());
        }

        match tool_name {
            "web_read" => {
                let url = arguments["url"]
                    .as_str()
                    .ok_or_else(|| "missing string parameter `url`".to_string())?;
                let page =
                    fetch_public_url_sandboxed(&self.firewall, url, Duration::from_secs(6), cancel)
                        .await
                        .map_err(|e| e.to_string())?;
                // Truncate PLAIN text BEFORE XML-escaping & tag wrapping so closing tags & entities are NEVER sliced!
                let (plain_body, extra_trunc) =
                    truncate_plain_chars(&page.text, MAX_WEB_DOC_PLAIN_CHARS);
                Ok(format!(
                    "<fetched_web_doc url=\"{}\" truncated=\"{}\">\n{}\n</fetched_web_doc>",
                    escape_xml_text(&page.url),
                    page.truncated || extra_trunc,
                    escape_xml_text(&plain_body)
                ))
            }
            "web_search" => {
                let query = arguments["query"]
                    .as_str()
                    .ok_or_else(|| "missing string parameter `query`".to_string())?;
                self.run_web_search(query, cancel).await
            }
            "memory_recall" => {
                let query = arguments["query"]
                    .as_str()
                    .ok_or_else(|| "missing string parameter `query`".to_string())?
                    .to_string();
                let limit = arguments["limit"].as_u64().unwrap_or(3).clamp(1, 5) as usize;
                let mem = Arc::clone(&self.memory);
                let scope = ctx.active_scope.clone();
                let res =
                    tokio::task::spawn_blocking(move || mem.recall(&scope, &query, None, limit))
                        .await
                        .map_err(|e| format!("join error: {e}"))?
                        .map_err(|e| e.to_string())?;
                let mut lines = Vec::new();
                for w in res.wiki_chunks {
                    let (excerpt, _) = truncate_plain_chars(&w.excerpt, MAX_RECALL_LINE_CHARS);
                    lines.push(format!(
                        "- [wiki:{}#{}] {}",
                        escape_xml_text(&w.filename),
                        escape_xml_text(&w.heading),
                        escape_xml_text(&excerpt)
                    ));
                }
                for t in res.transcript_excerpts {
                    let (text, _) = truncate_plain_chars(&t.text, MAX_RECALL_LINE_CHARS);
                    lines.push(format!(
                        "- [ev:{}] {}: {}",
                        t.seq,
                        escape_xml_text(&t.actor_name),
                        escape_xml_text(&text)
                    ));
                }
                if lines.is_empty() {
                    Ok("No matching scoped memory found.".to_string())
                } else {
                    Ok(lines.join("\n"))
                }
            }
            "schedule_reminder" => {
                let delay = arguments["delay_seconds"]
                    .as_i64()
                    .ok_or_else(|| "missing integer parameter `delay_seconds`".to_string())?;
                if !(MIN_REMINDER_DELAY_SECS..=MAX_REMINDER_DELAY_SECS).contains(&delay) {
                    return Err(format!(
                        "delay_seconds must be within {MIN_REMINDER_DELAY_SECS}..={MAX_REMINDER_DELAY_SECS}"
                    ));
                }
                let msg = arguments["message"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "missing non-empty parameter `message`".to_string())?
                    .chars()
                    .take(240)
                    .collect::<String>();
                let now = now_ms();
                let run_at = now.saturating_add(delay.saturating_mul(1_000));
                let task_id = format!("rem-{}", uuid::Uuid::new_v4());
                let mem = Arc::clone(&self.memory);
                let scope = ctx.active_scope.clone();
                let channel_id = ctx.channel_id.clone();
                let trig = ctx.trigger_event_id.clone();
                let req_id = ctx.requester_id.clone();
                let tier = ctx.effective_tier;
                let msg_c = msg.clone();
                let tid_c = task_id.clone();
                tokio::task::spawn_blocking(move || {
                    mem.schedule_reminder_atomic(
                        &tid_c,
                        &scope,
                        &channel_id,
                        &trig,
                        &req_id,
                        tier,
                        &msg_c,
                        run_at,
                        now,
                        MAX_SCHEDULED_REMINDERS_PER_SCOPE,
                        MAX_SCHEDULED_REMINDERS_PER_ACTOR,
                    )
                    .map_err(|e| e.to_string())
                })
                .await
                .map_err(|e| format!("join error: {e}"))??;
                Ok(format!("Scheduled reminder `{task_id}` in {delay}s: {msg}"))
            }
            other => Err(format!("unknown tool `{other}`")),
        }
    }
}

#[async_trait]
impl ToolExecutor for SandboxedToolExecutor {
    fn definitions(&self, effective_tier: TrustTier) -> Vec<ToolSpec> {
        self.definitions_inner(effective_tier, true)
    }

    async fn execute(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        ctx: &ToolCallContext,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        self.execute_inner(tool_name, arguments, ctx, cancel).await
    }
}

/// Per-`SlowWorker`-execution wrapper enforcing reminder-intent gating and max 1 reminder per task run
/// (prevents indirect prompt injection from web pages spamming reminders or locking out scope quota).
struct TaskScopedToolExecutor {
    inner: Arc<SandboxedToolExecutor>,
    allow_reminder_for_member: bool,
    reminders_used: AtomicUsize,
}

#[async_trait]
impl ToolExecutor for TaskScopedToolExecutor {
    fn definitions(&self, effective_tier: TrustTier) -> Vec<ToolSpec> {
        let include_reminder =
            self.allow_reminder_for_member || effective_tier >= TrustTier::Trusted;
        self.inner
            .definitions_inner(effective_tier, include_reminder)
    }

    async fn execute(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        ctx: &ToolCallContext,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        if tool_name == "schedule_reminder" {
            let allowed =
                self.allow_reminder_for_member || ctx.effective_tier >= TrustTier::Trusted;
            if !allowed {
                return Err(
                    "schedule_reminder denied: explicit reminder intent or Trusted+ tier required"
                        .to_string(),
                );
            }
            let prev = self.reminders_used.fetch_add(1, Ordering::SeqCst);
            if prev >= MAX_REMINDERS_PER_TASK_RUN {
                self.reminders_used.fetch_sub(1, Ordering::SeqCst);
                return Err("per-turn schedule_reminder limit (1) exceeded".to_string());
            }
            let res = self
                .inner
                .execute_inner(tool_name, arguments, ctx, cancel)
                .await;
            if res.is_err() {
                // Refund slot on validation/policy error so the model can correct bad arguments in-turn
                self.reminders_used.fetch_sub(1, Ordering::SeqCst);
            }
            return res;
        }
        self.inner
            .execute_inner(tool_name, arguments, ctx, cancel)
            .await
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::ActiveScope;
    use tempfile::tempdir;

    #[tokio::test]
    async fn sandboxed_tool_executor_enforces_tier_ssrf_per_actor_and_per_turn_reminder_caps() {
        let dir = tempdir().unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone()).unwrap());
        let exec = Arc::new(SandboxedToolExecutor::new(fw, Arc::clone(&store), None));
        let group = ActiveScope::group("qq", "1001").unwrap();

        // UNKNOWN tier gets zero tools and cannot execute
        assert!(exec.definitions(TrustTier::Unknown).is_empty());
        let ctx_unknown = ToolCallContext {
            active_scope: group.clone(),
            channel_id: "1001".into(),
            trigger_event_id: "ev-u".into(),
            requester_id: "stranger".into(),
            effective_tier: TrustTier::Unknown,
        };
        assert!(
            exec.execute(
                "schedule_reminder",
                serde_json::json!({"delay_seconds": 60, "message": "spam"}),
                &ctx_unknown,
                CancellationToken::new(),
            )
            .await
            .is_err()
        );

        let ctx_member = ToolCallContext {
            active_scope: group.clone(),
            channel_id: "1001".into(),
            trigger_event_id: "ev-1".into(),
            requester_id: "u1".into(),
            effective_tier: TrustTier::Member,
        };
        // Anti-SSRF blocks local web_read
        assert!(
            exec.execute(
                "web_read",
                serde_json::json!({"url": "http://127.0.0.1:3000/secret"}),
                &ctx_member,
                CancellationToken::new(),
            )
            .await
            .is_err()
        );

        // Task-scoped executor without reminder intent hides and denies `schedule_reminder` for Member
        let scoped_no_rem = exec.scoped_for_task(false);
        assert!(
            !scoped_no_rem
                .definitions(TrustTier::Member)
                .iter()
                .any(|d| d.name == "schedule_reminder")
        );
        assert!(
            scoped_no_rem
                .execute(
                    "schedule_reminder",
                    serde_json::json!({"delay_seconds": 30, "message": "injected"}),
                    &ctx_member,
                    CancellationToken::new(),
                )
                .await
                .is_err()
        );

        // Task-scoped executor WITH reminder intent allows at most 1 reminder per task run!
        let scoped_ok = exec.scoped_for_task(true);
        let rem_res = scoped_ok
            .execute(
                "schedule_reminder",
                serde_json::json!({"delay_seconds": 30, "message": "提醒大家发版"}),
                &ctx_member,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(rem_res.contains("Scheduled reminder"));
        assert!(
            scoped_ok
                .execute(
                    "schedule_reminder",
                    serde_json::json!({"delay_seconds": 30, "message": "第二条刷屏"}),
                    &ctx_member,
                    CancellationToken::new(),
                )
                .await
                .is_err()
        );

        // Per-actor cap (3) enforced atomically across turns
        for i in 0..2 {
            exec.execute(
                "schedule_reminder",
                serde_json::json!({"delay_seconds": 30, "message": format!("r-{i}")}),
                &ctx_member,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        }
        assert!(
            exec.execute(
                "schedule_reminder",
                serde_json::json!({"delay_seconds": 30, "message": "4th blocked"}),
                &ctx_member,
                CancellationToken::new(),
            )
            .await
            .is_err()
        );

        let due = store.claim_due_reminders(now_ms() + 60_000).unwrap();
        assert_eq!(due.len(), 3);
        assert_eq!(due[0].channel_id, "1001");
        assert_eq!(due[0].goal, "提醒大家发版");
    }
}
