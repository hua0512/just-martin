//! System-0-sandboxed skills & `ToolExecutor` for Slow-Brain multi-step `run_tool_loop`.

pub mod web_read;

use crate::core::seams::{ToolCallContext, ToolExecutor, ToolSpec};
use crate::core::types::TrustTier;
use crate::harness::firewall::{ScopeFirewall, escape_xml_text};
use crate::memory::store::ScopedMemoryStore;
use crate::skills::web_read::fetch_public_url_sandboxed;
use async_trait::async_trait;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

const MAX_TOOL_RESULT_CHARS: usize = 4_000;
const MAX_SCHEDULED_REMINDERS_PER_SCOPE: usize = 16;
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

#[derive(Debug, Clone)]
pub struct SearchApiConfig {
    pub endpoint: String,
    pub api_key: Option<String>,
}

/// System-0-sandboxed tool executor injected into `LlmSeam::run_tool_loop`.
/// Every call enforces `effective_tier`, `ScopeFirewall` IFC isolation, Anti-SSRF pinning,
/// output length caps, and per-scope reminder spam limits.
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
            let resp = req
                .send()
                .await
                .map_err(|e| format!("search request failed: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("search API HTTP {}", resp.status()));
            }
            let body: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| format!("invalid search JSON: {e}"))?;

            let mut lines = Vec::new();
            let results = body["results"]
                .as_array()
                .or_else(|| body["web"]["results"].as_array());
            if let Some(arr) = results {
                for item in arr.iter().take(5) {
                    let title = item["title"].as_str().unwrap_or("");
                    let url = item["url"].as_str().unwrap_or("");
                    let snippet = item["content"]
                        .as_str()
                        .or_else(|| item["snippet"].as_str())
                        .or_else(|| item["description"].as_str())
                        .unwrap_or("");
                    lines.push(format!(
                        "<result url=\"{}\" title=\"{}\">{}</result>",
                        escape_xml_text(url),
                        escape_xml_text(title),
                        escape_xml_text(&snippet.chars().take(400).collect::<String>())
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
}

#[async_trait]
impl ToolExecutor for SandboxedToolExecutor {
    fn definitions(&self, effective_tier: TrustTier) -> Vec<ToolSpec> {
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
            ToolSpec {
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
            },
        ];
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

    async fn execute(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        ctx: &ToolCallContext,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        if ctx.effective_tier < TrustTier::Member {
            return Err("insufficient trust tier for tool execution".to_string());
        }

        let raw = match tool_name {
            "web_read" => {
                let url = arguments["url"]
                    .as_str()
                    .ok_or_else(|| "missing string parameter `url`".to_string())?;
                let page =
                    fetch_public_url_sandboxed(&self.firewall, url, Duration::from_secs(6), cancel)
                        .await
                        .map_err(|e| e.to_string())?;
                format!(
                    "<fetched_web_doc url=\"{}\" truncated=\"{}\">\n{}\n</fetched_web_doc>",
                    escape_xml_text(&page.url),
                    page.truncated,
                    escape_xml_text(&page.text)
                )
            }
            "web_search" => {
                let query = arguments["query"]
                    .as_str()
                    .ok_or_else(|| "missing string parameter `query`".to_string())?;
                self.run_web_search(query, cancel).await?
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
                    lines.push(format!(
                        "- [wiki:{}#{}] {}",
                        escape_xml_text(&w.filename),
                        escape_xml_text(&w.heading),
                        escape_xml_text(&w.excerpt)
                    ));
                }
                for t in res.transcript_excerpts {
                    lines.push(format!(
                        "- [ev:{}] {}: {}",
                        t.seq,
                        escape_xml_text(&t.actor_name),
                        escape_xml_text(&t.text)
                    ));
                }
                if lines.is_empty() {
                    "No matching scoped memory found.".to_string()
                } else {
                    lines.join("\n")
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
                let trig = ctx.trigger_event_id.clone();
                let req_id = ctx.requester_id.clone();
                let tier = ctx.effective_tier;
                let msg_c = msg.clone();
                let tid_c = task_id.clone();
                tokio::task::spawn_blocking(move || -> Result<(), String> {
                    let count = mem
                        .count_scheduled_reminders(&scope)
                        .map_err(|e| e.to_string())?;
                    if count >= MAX_SCHEDULED_REMINDERS_PER_SCOPE {
                        return Err("per-scope scheduled reminder cap reached".to_string());
                    }
                    mem.insert_worker_task(
                        &tid_c,
                        &scope,
                        &trig,
                        &req_id,
                        tier,
                        &msg_c,
                        "[\"schedule_reminder\"]",
                        "SCHEDULED",
                        Some(run_at),
                        now,
                    )
                    .map_err(|e| e.to_string())
                })
                .await
                .map_err(|e| format!("join error: {e}"))??;
                format!("Scheduled reminder `{task_id}` in {delay}s: {msg}")
            }
            other => return Err(format!("unknown tool `{other}`")),
        };

        if raw.chars().count() > MAX_TOOL_RESULT_CHARS {
            let truncated: String = raw.chars().take(MAX_TOOL_RESULT_CHARS).collect();
            Ok(format!("{truncated}...[truncated]"))
        } else {
            Ok(raw)
        }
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
    async fn sandboxed_tool_executor_enforces_tier_ssrf_and_schedules_reminders() {
        let dir = tempdir().unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone()).unwrap());
        let exec = SandboxedToolExecutor::new(fw, Arc::clone(&store), None);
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
        let ssrf_res = exec
            .execute(
                "web_read",
                serde_json::json!({"url": "http://127.0.0.1:3000/secret"}),
                &ctx_member,
                CancellationToken::new(),
            )
            .await;
        assert!(ssrf_res.is_err());

        // Legitimate reminder schedules and becomes claimable once due
        let rem_res = exec
            .execute(
                "schedule_reminder",
                serde_json::json!({"delay_seconds": 30, "message": "提醒大家发版"}),
                &ctx_member,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(rem_res.contains("Scheduled reminder"));
        let due = store.claim_due_reminders(now_ms() + 60_000).unwrap();
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].2, "提醒大家发版");
    }
}
