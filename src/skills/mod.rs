//! System-0-sandboxed skills & `ToolExecutor` for Slow-Brain multi-step `run_tool_loop`.

pub mod asr;
pub mod mcp;
pub mod search;
pub mod web_read;

use crate::core::seams::{
    EmbeddingPurpose, EmbeddingSeam, SearchDepth, SearchInput, SearchSeam, SearchTimeRange,
    SearchTopic, ToolCallContext, ToolExecutor, ToolSpec,
};
use crate::core::types::{ActiveScope, MemoryScope, TaskComplexity, TrustTier, WikiFilename};
use crate::harness::firewall::{ScopeFirewall, escape_xml_text};
use crate::memory::store::{
    CasExpectation, DenseQueryVector, RecallFilter, RecallQuery, ScopedMemoryStore,
};
use crate::skills::mcp::McpGateway;
use crate::skills::search::TavilySearchProvider;
use crate::skills::web_read::fetch_public_url_sandboxed;
use async_trait::async_trait;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

const MAX_WEB_DOC_PLAIN_CHARS: usize = 3_600;
const MAX_RECALL_LINE_CHARS: usize = 360;
const MAX_SCHEDULED_REMINDERS_PER_SCOPE: usize = 16;
const MAX_SCHEDULED_REMINDERS_PER_ACTOR: usize = 3;
const MAX_REMINDERS_PER_TASK_RUN: usize = 1;
const MAX_MUTATING_MCP_CALLS_PER_TASK: usize = 2;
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
        SkillDescriptor {
            id: "update_self_status",
            summary: "OWNER-DM-only update to Martin's public cross-scope self/INDEX.md status card",
        },
    ]
}

/// Applies an explicit OWNER public-status update to `self/INDEX.md` using optimistic CAS
/// and strict `<!-- pin -->` preservation (RFC-0001 §3.2). Shared by the `update_self_status`
/// DM-only tool and the `just-martin self-status` CLI.
pub fn apply_owner_self_status_update(
    memory: &ScopedMemoryStore,
    mode: &str,
    raw_content: &str,
) -> Result<String, String> {
    let cleaned: String = raw_content
        .chars()
        .filter(|&c| !c.is_control() || c == '\n' || c == '\t')
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Err("content must be non-empty".to_string());
    }
    if trimmed.chars().count() > 2_000 {
        return Err("content exceeds 2000 character limit".to_string());
    }

    let (current_body, current_sha) = memory
        .read_disk_wiki_with_sha(&MemoryScope::SelfPublic, WikiFilename::Index)
        .map_err(|e| e.to_string())?;

    let next_body = match mode.trim().to_ascii_lowercase().as_str() {
        "replace" => {
            // Preserve every human-authored `<!-- pin -->...<!-- /pin -->` block verbatim so an LLM
            // tool call cannot accidentally drop operator-pinned core facts in `self/INDEX.md`.
            let mut rest = current_body.as_str();
            while let Some(start) = rest.find("<!-- pin -->") {
                let after = &rest[start..];
                if let Some(end_rel) = after.find("<!-- /pin -->") {
                    let block = &after[..end_rel + "<!-- /pin -->".len()];
                    if !trimmed.contains(block) {
                        return Err(
                            "replace denied: existing <!-- pin -->...<!-- /pin --> block must be preserved verbatim"
                                .to_string(),
                        );
                    }
                    rest = &after[end_rel + "<!-- /pin -->".len()..];
                } else {
                    break;
                }
            }
            trimmed.to_string()
        }
        "append" | "" => {
            let line = trimmed
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            let bullet = if line.starts_with("- ") {
                line
            } else {
                format!("- {line}")
            };
            let mut lines: Vec<String> = if current_body.trim().is_empty() {
                vec!["# Self Public Status".to_string()]
            } else {
                current_body.lines().map(str::to_string).collect()
            };
            lines.push(bullet);
            // Keep total size safely under `INDEX.md` 2,400-char System 0 budget by trimming
            // the oldest non-pinned, non-heading lines first (never trimming inside pin blocks!).
            while lines.join("\n").chars().count() > 2_350 {
                let mut inside_pin = false;
                let mut drop_pos = None;
                for (idx, l) in lines.iter().enumerate() {
                    let lt = l.trim();
                    if lt.contains("<!-- pin -->") {
                        inside_pin = true;
                    }
                    if !inside_pin
                        && !lt.is_empty()
                        && !lt.starts_with('#')
                        && lt.starts_with('-')
                        && idx + 1 < lines.len()
                    {
                        drop_pos = Some(idx);
                        break;
                    }
                    if lt.contains("<!-- /pin -->") {
                        inside_pin = false;
                    }
                }
                if let Some(pos) = drop_pos {
                    lines.remove(pos);
                } else {
                    break;
                }
            }
            lines.join("\n")
        }
        other => {
            return Err(format!(
                "invalid mode `{other}` (expected \"append\" or \"replace\")"
            ));
        }
    };

    memory
        .atomic_write_wiki_with_cas(
            &MemoryScope::SelfPublic,
            TrustTier::Owner,
            &MemoryScope::SelfPublic,
            WikiFilename::Index,
            CasExpectation::from_read_sha(current_sha.as_deref()),
            &next_body,
            true,
        )
        .map_err(|e| e.to_string())?;
    Ok(next_body)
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
    search: Option<Arc<dyn SearchSeam>>,
    embedding: Option<Arc<dyn EmbeddingSeam>>,
    mcp: Option<Arc<McpGateway>>,
}

impl SandboxedToolExecutor {
    pub fn new(
        firewall: ScopeFirewall,
        memory: Arc<ScopedMemoryStore>,
        search_cfg: Option<SearchApiConfig>,
    ) -> Self {
        let search: Option<Arc<dyn SearchSeam>> = search_cfg.map(|cfg| {
            Arc::new(TavilySearchProvider::new(
                "tavily-compat",
                cfg.endpoint,
                cfg.api_key,
                SearchDepth::Basic,
                Duration::from_secs(8),
            )) as Arc<dyn SearchSeam>
        });
        Self::with_search_seam(firewall, memory, search)
    }

    pub fn with_search_seam(
        firewall: ScopeFirewall,
        memory: Arc<ScopedMemoryStore>,
        search: Option<Arc<dyn SearchSeam>>,
    ) -> Self {
        Self {
            firewall,
            memory,
            search,
            embedding: None,
            mcp: None,
        }
    }

    pub fn with_seams(
        firewall: ScopeFirewall,
        memory: Arc<ScopedMemoryStore>,
        search: Option<Arc<dyn SearchSeam>>,
        embedding: Option<Arc<dyn EmbeddingSeam>>,
    ) -> Self {
        Self {
            firewall,
            memory,
            search,
            embedding,
            mcp: None,
        }
    }

    pub fn with_all_seams(
        firewall: ScopeFirewall,
        memory: Arc<ScopedMemoryStore>,
        search: Option<Arc<dyn SearchSeam>>,
        embedding: Option<Arc<dyn EmbeddingSeam>>,
        mcp: Option<Arc<McpGateway>>,
    ) -> Self {
        Self {
            firewall,
            memory,
            search,
            embedding,
            mcp,
        }
    }

    /// Creates a per-`SlowWorker`-execution wrapper enforcing max 1 `schedule_reminder` per turn,
    /// scope + complexity binding for two-tier progressive MCP tools, and pessimistic side-effect
    /// receipt tracking so mid-loop model failover never duplicates mutating calls.
    pub fn scoped_for_task(
        self: &Arc<Self>,
        allow_reminder_for_member: bool,
    ) -> Arc<dyn ToolExecutor> {
        let fallback_scope = ActiveScope::group("local-sim", "default").expect("static safe scope");
        self.scoped_for_task_ctx(
            allow_reminder_for_member,
            fallback_scope,
            TaskComplexity::DeepPlan,
        )
    }

    pub fn scoped_for_task_ctx(
        self: &Arc<Self>,
        allow_reminder_for_member: bool,
        active_scope: ActiveScope,
        complexity: TaskComplexity,
    ) -> Arc<dyn ToolExecutor> {
        self.scoped_for_task_ctx_with_packs(
            allow_reminder_for_member,
            active_scope,
            complexity,
            Vec::new(),
        )
    }

    pub fn scoped_for_task_ctx_with_packs(
        self: &Arc<Self>,
        allow_reminder_for_member: bool,
        active_scope: ActiveScope,
        complexity: TaskComplexity,
        mounted_knowledge_packs: Vec<String>,
    ) -> Arc<dyn ToolExecutor> {
        Arc::new(TaskScopedToolExecutor {
            inner: Arc::clone(self),
            allow_reminder_for_member,
            active_scope,
            complexity,
            mounted_knowledge_packs,
            reminders_used: AtomicUsize::new(0),
            mutating_mcp_calls: AtomicUsize::new(0),
            committed_side_effects: AtomicBool::new(false),
            committed_receipts: std::sync::Mutex::new(Vec::new()),
        })
    }

    async fn run_web_search(
        &self,
        query: &str,
        depth: SearchDepth,
        topic: SearchTopic,
        time_range: Option<SearchTimeRange>,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        let Some(search) = self.search.as_ref() else {
            return Err(
                "web_search is not configured (configure roles.search or SEARCH_API_ENDPOINT)"
                    .to_string(),
            );
        };
        let out = search
            .search(SearchInput {
                query: query.to_string(),
                max_results: 5,
                depth,
                topic,
                time_range,
                cancel,
            })
            .await?;

        let mut lines = Vec::new();
        if let Some(ans) = out
            .synthesized_answer
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let (clipped, _) = truncate_plain_chars(ans, 1_200);
            lines.push(format!(
                "<synthesized_answer provider=\"{}\">{}</synthesized_answer>",
                escape_xml_text(&out.provider_used),
                escape_xml_text(&clipped)
            ));
        }
        for item in out.items.iter().take(5) {
            let (title, _) = truncate_plain_chars(&item.title, 120);
            let (url, _) = truncate_plain_chars(&item.url, 300);
            let (snippet, _) = truncate_plain_chars(&item.snippet, 360);
            let pub_attr = item
                .published_date
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|d| format!(" published=\"{}\"", escape_xml_text(d)))
                .unwrap_or_default();
            lines.push(format!(
                "<result url=\"{}\" title=\"{}\"{pub_attr}>{}</result>",
                escape_xml_text(&url),
                escape_xml_text(&title),
                escape_xml_text(&snippet)
            ));
        }
        if lines.is_empty() {
            Ok("<search_results empty=\"true\"/>".to_string())
        } else {
            Ok(format!(
                "<search_results provider=\"{}\">\n{}\n</search_results>",
                escape_xml_text(&out.provider_used),
                lines.join("\n")
            ))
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
        if self.search.is_some() {
            specs.push(ToolSpec {
                name: "web_search".to_string(),
                description:
                    "Search the public web for up-to-date facts, recent news, docs, or version numbers. For recent/breaking news, set topic=\"news\" and time_range (\"day\"/\"week\"/\"month\")."
                        .to_string(),
                parameters_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Web search query" },
                        "topic": {
                            "type": "string",
                            "enum": ["general", "news"],
                            "description": "Optional search vertical; use \"news\" for current events or breaking news"
                        },
                        "time_range": {
                            "type": "string",
                            "enum": ["day", "week", "month", "year"],
                            "description": "Optional recency filter for time-sensitive queries"
                        }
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
        self.execute_inner_with_packs(tool_name, arguments, ctx, &[], cancel)
            .await
    }

    async fn execute_inner_with_packs(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        ctx: &ToolCallContext,
        mounted_knowledge_packs: &[String],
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
                let topic = SearchTopic::parse_opt(arguments["topic"].as_str());
                let time_range = SearchTimeRange::parse_opt(arguments["time_range"].as_str());
                self.run_web_search(query, ctx.search_depth, topic, time_range, cancel)
                    .await
            }
            "memory_recall" => {
                let query = arguments["query"]
                    .as_str()
                    .ok_or_else(|| "missing string parameter `query`".to_string())?
                    .to_string();
                let limit = arguments["limit"].as_u64().unwrap_or(3).clamp(1, 5) as usize;
                // StandaloneTool mode: SlowWorker does NOT receive Zone 2/3 or `people.md`, so KEEP
                // `INDEX.md`, `people.md`, and recent events, excluding only triggering `source_event_ids`.
                let mut exclude_ids = ctx.source_event_ids.clone();
                if !ctx.trigger_event_id.is_empty() && !exclude_ids.contains(&ctx.trigger_event_id)
                {
                    exclude_ids.push(ctx.trigger_event_id.clone());
                }
                let filter = RecallFilter {
                    exclude_index_md: false,
                    exclude_people_actor_ids: Vec::new(),
                    exclude_events_from_seq: None,
                    exclude_event_seqs: Vec::new(),
                    exclude_event_ids: exclude_ids,
                    mounted_knowledge_packs: mounted_knowledge_packs.to_vec(),
                };
                let mut recall_query = RecallQuery {
                    primary_text: query.clone(),
                    reference_ts: Some(now_ms()),
                    ..Default::default()
                };
                // Expand third-person nickname/alias references inside this scope so SlowWorker
                // finds members and historical messages across nickname changes.
                {
                    let mem_alias = Arc::clone(&self.memory);
                    let scope_alias = ctx.active_scope.clone();
                    let q_alias = query.clone();
                    if let Ok(Ok(expanded_names)) = tokio::task::spawn_blocking(move || {
                        let mentioned = mem_alias.resolve_mentioned_actors_by_alias(
                            &scope_alias,
                            &q_alias,
                            &[],
                            3,
                        )?;
                        let ids: Vec<String> = mentioned.into_iter().map(|(id, _)| id).collect();
                        if ids.is_empty() {
                            return Ok::<Vec<String>, crate::memory::store::MemoryError>(Vec::new());
                        }
                        let map = mem_alias.load_actor_aliases(&scope_alias, &ids)?;
                        let mut out = Vec::new();
                        for aid in &ids {
                            if let Some(aliases) = map.get(aid) {
                                for a in aliases {
                                    if !out.iter().any(|x| x == a) {
                                        out.push(a.clone());
                                    }
                                }
                            }
                        }
                        Ok(out)
                    })
                    .await
                    {
                        recall_query.speaker_names = expanded_names;
                    }
                }
                // Optional Stage B query embedding (strictly outside SQLite lock; fail-soft to pure FTS5)
                let dense = if let Some(emb) = self.embedding.as_ref() {
                    let q_clip: String = query.chars().take(300).collect();
                    match emb
                        .embed(
                            &[q_clip],
                            EmbeddingPurpose::Query,
                            Duration::from_millis(500),
                            cancel.clone(),
                        )
                        .await
                    {
                        Ok(mut out) if !out.vectors.is_empty() => Some(DenseQueryVector {
                            model_fingerprint: out.model_fingerprint,
                            vector: out.vectors.swap_remove(0),
                            min_cosine: out.min_cosine,
                        }),
                        Ok(_) => None,
                        Err(e) => {
                            tracing::debug!(error = %e, "memory_recall query embedding failed; falling back to FTS5");
                            None
                        }
                    }
                } else {
                    None
                };
                let mem = Arc::clone(&self.memory);
                let scope = ctx.active_scope.clone();
                let res = tokio::task::spawn_blocking(move || {
                    mem.recall_with_options(
                        &scope,
                        &recall_query,
                        &filter,
                        dense.as_ref(),
                        None,
                        limit,
                    )
                })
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
                    let speaker = if !t.actor_id.is_empty() && t.actor_id != t.actor_name {
                        format!("{}(@{})", t.actor_name, t.actor_id)
                    } else {
                        t.actor_name.clone()
                    };
                    lines.push(format!(
                        "- [ev:{}] {}: {}",
                        t.seq,
                        escape_xml_text(&speaker),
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
                let sources = ctx.source_event_ids.clone();
                let req_id = ctx.requester_id.clone();
                let tier = ctx.effective_tier;
                let msg_c = msg.clone();
                let tid_c = task_id.clone();
                tokio::task::spawn_blocking(move || {
                    mem.schedule_reminder_atomic_with_sources(
                        &tid_c,
                        &scope,
                        &channel_id,
                        &trig,
                        &sources,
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

/// Per-`SlowWorker`-execution wrapper enforcing:
/// - Reminder-intent gating & max 1 `schedule_reminder` per turn;
/// - Scope + complexity binding for two-tier progressive MCP disclosure (`hot` <= 6 + `mcp_discover`/`mcp_invoke`);
/// - Pessimistic side-effect fence & committed receipts (`MAX_MUTATING_MCP_CALLS_PER_TASK = 2`) so
///   mid-loop model failover never replays mutating tools and users are notified instead of ghosted.
struct TaskScopedToolExecutor {
    inner: Arc<SandboxedToolExecutor>,
    allow_reminder_for_member: bool,
    active_scope: ActiveScope,
    complexity: TaskComplexity,
    mounted_knowledge_packs: Vec<String>,
    reminders_used: AtomicUsize,
    mutating_mcp_calls: AtomicUsize,
    committed_side_effects: AtomicBool,
    committed_receipts: std::sync::Mutex<Vec<String>>,
}

#[async_trait]
impl ToolExecutor for TaskScopedToolExecutor {
    fn definitions(&self, effective_tier: TrustTier) -> Vec<ToolSpec> {
        let include_reminder =
            self.allow_reminder_for_member || effective_tier >= TrustTier::Trusted;
        let mut specs = self
            .inner
            .definitions_inner(effective_tier, include_reminder);
        // RFC-0001 §3.2: `self/INDEX.md` public-status updates are strictly OWNER-DM-only;
        // omitting this tool outside OWNER private DMs avoids any prompt-token or KV-cache cost in groups.
        if self.active_scope.is_private() && effective_tier == TrustTier::Owner {
            specs.push(ToolSpec {
                name: "update_self_status".to_string(),
                description: "Update Martin's public cross-scope self/INDEX.md status card when the Owner explicitly asks to publish public status or profile updates (never include private/DM secrets).".to_string(),
                parameters_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": ["append", "replace"],
                            "description": "Use \"append\" (default) to add a bullet line preserving existing entries, or \"replace\" to rewrite the whole public status card (all <!-- pin --> lines must stay intact)"
                        },
                        "content": {
                            "type": "string",
                            "description": "Public status line (append) or full markdown card (replace), <= 2000 chars"
                        }
                    },
                    "required": ["content"]
                }),
            });
        }
        if effective_tier >= TrustTier::Member
            && let Some(mcp) = self.inner.mcp.as_ref()
        {
            specs.extend(mcp.hot_tool_specs(&self.active_scope, effective_tier, self.complexity));
            if mcp.has_catalog_tools_for(&self.active_scope, effective_tier, self.complexity) {
                specs.push(ToolSpec {
                    name: "mcp_discover".to_string(),
                    description: "Search authorized external MCP tools available in this chat scope by capability or keyword.".to_string(),
                    parameters_schema: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "query": { "type": "string", "description": "Short keywords describing the external tool capability needed" },
                            "limit": { "type": "integer", "minimum": 1, "maximum": 5 }
                        },
                        "required": ["query"]
                    }),
                });
                specs.push(ToolSpec {
                    name: "mcp_invoke".to_string(),
                    description: "Invoke an authorized external MCP tool discovered via `mcp_discover` by its exact `tool_id`.".to_string(),
                    parameters_schema: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "tool_id": { "type": "string", "description": "Exact canonical tool_id returned by mcp_discover" },
                            "arguments": { "type": "object", "description": "JSON arguments matching the discovered tool schema" }
                        },
                        "required": ["tool_id", "arguments"]
                    }),
                });
            }
        }
        specs
    }

    fn has_committed_side_effects(&self) -> bool {
        self.committed_side_effects.load(Ordering::SeqCst)
    }

    fn committed_receipts(&self) -> Vec<String> {
        self.committed_receipts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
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
        if tool_name == "update_self_status" {
            if !self.active_scope.is_private()
                || !ctx.active_scope.is_private()
                || ctx.effective_tier != TrustTier::Owner
            {
                return Err(
                    "update_self_status denied: only Owner in a private DM may update self/INDEX.md"
                        .to_string(),
                );
            }
            let content = arguments["content"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "missing non-empty parameter `content`".to_string())?
                .to_string();
            let mode = arguments["mode"].as_str().unwrap_or("append").to_string();
            let mem = Arc::clone(&self.inner.memory);
            // Pessimistic side-effect fence before writing `self/INDEX.md` so mid-loop failover
            // never duplicates public status updates.
            self.committed_side_effects.store(true, Ordering::SeqCst);
            let updated = tokio::task::spawn_blocking(move || {
                apply_owner_self_status_update(&mem, &mode, &content)
            })
            .await
            .map_err(|e| format!("join error: {e}"))??;
            let receipt = format!(
                "Updated public self/INDEX.md ({} chars).",
                updated.chars().count()
            );
            self.committed_receipts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(receipt.clone());
            return Ok(receipt);
        }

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
            match &res {
                Ok(receipt) => {
                    self.committed_side_effects.store(true, Ordering::SeqCst);
                    self.committed_receipts
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(receipt.clone());
                }
                Err(_) => {
                    self.reminders_used.fetch_sub(1, Ordering::SeqCst);
                }
            }
            return res;
        }

        if tool_name == "mcp_discover" {
            let Some(mcp) = self.inner.mcp.as_ref() else {
                return Err("MCP gateway is not configured".to_string());
            };
            let query = arguments["query"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "missing non-empty parameter `query`".to_string())?;
            let limit = arguments["limit"].as_u64().unwrap_or(5).clamp(1, 5) as usize;
            return mcp
                .discover_tools(
                    query,
                    &ctx.active_scope,
                    ctx.effective_tier,
                    self.complexity,
                    limit,
                    cancel,
                )
                .await;
        }

        if tool_name == "mcp_invoke" || tool_name.starts_with("mcp__") {
            let Some(mcp) = self.inner.mcp.as_ref() else {
                return Err("MCP gateway is not configured".to_string());
            };
            let (canonical_id, call_args) = if tool_name == "mcp_invoke" {
                let tid = arguments["tool_id"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "missing non-empty parameter `tool_id`".to_string())?
                    .to_string();
                let args = arguments
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                if !args.is_object() {
                    return Err("parameter `arguments` must be a JSON object".to_string());
                }
                (tid, args)
            } else {
                if !arguments.is_object() {
                    return Err("MCP tool arguments must be a JSON object".to_string());
                }
                (tool_name.to_string(), arguments)
            };

            let entry = mcp.resolve_authorized_tool(
                &canonical_id,
                &ctx.active_scope,
                ctx.effective_tier,
                self.complexity,
            )?;

            // Validate arguments BEFORE tripping pessimistic side-effect fence so bad args can be retried cleanly
            crate::skills::mcp::security::validate_arguments_against_schema(
                &call_args,
                &entry.input_schema,
            )
            .map_err(|e| format!("invalid arguments for `{}`: {e}", entry.canonical_id))?;

            let mutating = entry.mutability.is_mutating();
            if mutating {
                let prev = self.mutating_mcp_calls.fetch_add(1, Ordering::SeqCst);
                if prev >= MAX_MUTATING_MCP_CALLS_PER_TASK {
                    self.mutating_mcp_calls.fetch_sub(1, Ordering::SeqCst);
                    return Err(format!(
                        "per-turn mutating MCP call limit ({MAX_MUTATING_MCP_CALLS_PER_TASK}) exceeded"
                    ));
                }
            }

            let receipt_slot = std::sync::atomic::AtomicUsize::new(usize::MAX);
            let res = mcp
                .invoke_tool_with_pre_rpc_hook(&entry, call_args, &ctx.active_scope, cancel, || {
                    if mutating {
                        // Pessimistic side-effect fence: flip ONLY right before wire RPC
                        // (after SSRF, connect, semaphore, and rug-pull verification succeed)!
                        self.committed_side_effects.store(true, Ordering::SeqCst);
                        let mut receipts = self
                            .committed_receipts
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        let idx = receipts.len();
                        receipts.push(format!(
                            "MCP `{}:{}` dispatched (side-effecting)",
                            entry.server_id, entry.tool_name
                        ));
                        receipt_slot.store(idx, Ordering::SeqCst);
                    }
                })
                .await;
            let recorded_idx = receipt_slot.load(Ordering::SeqCst);
            if mutating && recorded_idx == usize::MAX {
                // Failed before RPC dispatch (SSRF/connect/semaphore/quarantine): release budget slot!
                self.mutating_mcp_calls.fetch_sub(1, Ordering::SeqCst);
            }
            if res.is_ok() && recorded_idx != usize::MAX {
                let mut receipts = self
                    .committed_receipts
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(slot) = receipts.get_mut(recorded_idx) {
                    *slot = format!(
                        "MCP `{}:{}` executed successfully",
                        entry.server_id, entry.tool_name
                    );
                }
            }
            return res;
        }

        self.inner
            .execute_inner_with_packs(
                tool_name,
                arguments,
                ctx,
                &self.mounted_knowledge_packs,
                cancel,
            )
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
            source_event_ids: vec!["ev-u".into()],
            requester_id: "stranger".into(),
            effective_tier: TrustTier::Unknown,
            search_depth: SearchDepth::Basic,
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
            source_event_ids: vec!["ev-1".into()],
            requester_id: "u1".into(),
            effective_tier: TrustTier::Member,
            search_depth: SearchDepth::Basic,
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

    #[tokio::test]
    async fn update_self_status_enforces_owner_dm_only_and_preserves_pins() {
        let dir =
            std::env::temp_dir().join(format!("just-martin-self-status-{}", uuid::Uuid::new_v4()));
        let fw = ScopeFirewall::default();
        let store = Arc::new(
            ScopedMemoryStore::open(dir.join("m.db"), dir.join("wiki"), fw.clone()).unwrap(),
        );
        // Seed a human-authored pinned block in `self/INDEX.md` on disk
        let self_index_path = dir.join("wiki").join("self").join("INDEX.md");
        std::fs::create_dir_all(self_index_path.parent().unwrap()).unwrap();
        std::fs::write(
            &self_index_path,
            "# Self\n<!-- pin -->\n- 核心人设不可删\n<!-- /pin -->\n",
        )
        .unwrap();
        store.sync_disk_wiki(&MemoryScope::SelfPublic).unwrap();

        let exec = Arc::new(SandboxedToolExecutor::new(fw, Arc::clone(&store), None));
        let group = ActiveScope::group("qq", "1001").unwrap();
        let dm = ActiveScope::private("qq", "owner-1").unwrap();

        // Group chat NEVER exposes `update_self_status`, even for Owner
        let group_exec = exec.scoped_for_task_ctx(false, group.clone(), TaskComplexity::DeepPlan);
        assert!(
            !group_exec
                .definitions(TrustTier::Owner)
                .iter()
                .any(|d| d.name == "update_self_status")
        );
        let group_ctx = ToolCallContext {
            active_scope: group,
            channel_id: "1001".into(),
            trigger_event_id: "e1".into(),
            source_event_ids: vec!["e1".into()],
            requester_id: "owner-1".into(),
            effective_tier: TrustTier::Owner,
            search_depth: SearchDepth::Basic,
        };
        assert!(
            group_exec
                .execute(
                    "update_self_status",
                    serde_json::json!({"content": "group leak"}),
                    &group_ctx,
                    CancellationToken::new(),
                )
                .await
                .is_err()
        );

        // Private DM hides & denies for Trusted (non-Owner), allows for Owner
        let dm_exec = exec.scoped_for_task_ctx(false, dm.clone(), TaskComplexity::DeepPlan);
        assert!(
            !dm_exec
                .definitions(TrustTier::Trusted)
                .iter()
                .any(|d| d.name == "update_self_status")
        );
        assert!(
            dm_exec
                .definitions(TrustTier::Owner)
                .iter()
                .any(|d| d.name == "update_self_status")
        );
        let dm_owner_ctx = ToolCallContext {
            active_scope: dm,
            channel_id: "owner-1".into(),
            trigger_event_id: "e2".into(),
            source_event_ids: vec!["e2".into()],
            requester_id: "owner-1".into(),
            effective_tier: TrustTier::Owner,
            search_depth: SearchDepth::Basic,
        };
        let res = dm_exec
            .execute(
                "update_self_status",
                serde_json::json!({"mode": "append", "content": "最近在玩 Rust 音频合成"}),
                &dm_owner_ctx,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(res.contains("Updated public self/INDEX.md"));
        assert!(dm_exec.has_committed_side_effects());

        // Replace dropping `<!-- pin -->` MUST fail closed!
        assert!(
            dm_exec
                .execute(
                    "update_self_status",
                    serde_json::json!({"mode": "replace", "content": "# Self\n- wiped"}),
                    &dm_owner_ctx,
                    CancellationToken::new(),
                )
                .await
                .is_err()
        );

        let (body, _) = store
            .read_disk_wiki_with_sha(&MemoryScope::SelfPublic, WikiFilename::Index)
            .unwrap();
        assert!(body.contains("<!-- pin -->"));
        assert!(body.contains("最近在玩 Rust 音频合成"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
