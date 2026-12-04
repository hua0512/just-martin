pub mod anthropic;
pub mod worker;

use crate::cognition::worker::{SlowTaskInput, SlowTaskOutput, SlowWorker};
use crate::core::seams::{
    DecisionEvalInput, DegradedReason, GenerateTextInput, GenerateTextOutput, LlmSeam, LogitBias,
    SeamError, ToolCallContext, ToolLoopInput, ToolLoopOutput,
};
use crate::core::types::{
    ActiveScope, ActorStance, ActorStanceTag, AnswerStatus, AttachmentKind, ChatTurn,
    DecisionAnswer, DecisionContext, DecisionMediaPart, DecisionQuestion, EventFrame,
    FourZonePrompt, GateAction, InboundEventKind, LlmTier, OrdinalLevel, OutboundAction,
    RoomTempoTag, StanceDelta, StanceReason, TempoDelta, TokenUsage, TrustTier,
    UntrustedEventSummary,
};
use crate::decision::DecisionRouter;
use crate::emotion::state_machine::{
    compute_gate_modulation, decay_actor_stance, decay_room_tempo, format_affect_tail,
    next_actor_stance, next_room_tempo,
};
use crate::harness::firewall::{
    ScopeFirewall, SingleActorLoopGuard, SlowBrainBudgetGuard, escape_xml_text,
    format_escaped_msg_tag,
};
use crate::memory::store::ScopedMemoryStore;
use crate::persona::PersonaRegistry;
use crate::skills::SearchApiConfig;
use crate::skills::web_read::extract_http_urls;
use async_trait::async_trait;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

/// Configuration for one LLM tier (`VoiceFast`, `WorkerStrong`, or `Vision`).
#[derive(Debug, Clone)]
pub struct LlmTierConfig {
    pub endpoint: String,
    pub api_key: String,
    pub model: String,
    pub temperature: f64,
}

/// Real OpenAI-compatible HTTP client supporting:
/// - Separate `Fast` (VoiceFast, 30s timeout) and `Strong`/`Vision` (90s timeout) tiers;
/// - Full-body Barge-in cancellation;
/// - `cached_tokens` telemetry across OpenAI (`prompt_tokens_details.cached_tokens`),
///   DeepSeek (`prompt_cache_hit_tokens`), and Anthropic-proxy (`cache_read_input_tokens`) schemas;
/// - Multimodal `image_url` blocks for `LlmTier::Vision`;
/// - Multi-step function-calling `run_tool_loop` bounded by `max_steps` with XML tool-result sandboxing.
pub struct OpenAiCompatibleLlm {
    fast_client: reqwest::Client,
    strong_client: reqwest::Client,
    fast: LlmTierConfig,
    strong: LlmTierConfig,
}

impl OpenAiCompatibleLlm {
    pub fn new(endpoint: String, api_key: String, model: String, temperature: f64) -> Self {
        let fast = LlmTierConfig {
            endpoint: endpoint.clone(),
            api_key: api_key.clone(),
            model: model.clone(),
            temperature,
        };
        let strong = LlmTierConfig {
            endpoint,
            api_key,
            model,
            temperature: temperature.min(0.4),
        };
        Self::with_tiers(fast, strong)
    }

    pub fn with_tiers(fast: LlmTierConfig, strong: LlmTierConfig) -> Self {
        let fast_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let strong_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(8))
            .timeout(Duration::from_secs(90))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            fast_client,
            strong_client,
            fast,
            strong,
        }
    }

    pub fn config_for_tier(&self, tier: LlmTier) -> &LlmTierConfig {
        match tier {
            LlmTier::Fast => &self.fast,
            LlmTier::Strong | LlmTier::Vision => &self.strong,
        }
    }

    fn client_for_tier(&self, tier: LlmTier) -> &reqwest::Client {
        match tier {
            LlmTier::Fast => &self.fast_client,
            LlmTier::Strong | LlmTier::Vision => &self.strong_client,
        }
    }
}

#[derive(Deserialize)]
struct ChatCompletionResp {
    choices: Vec<ChatChoice>,
    usage: Option<ChatUsage>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMessageResp,
}

#[derive(Deserialize)]
struct ChatMessageResp {
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<OpenAiToolCall>>,
}

#[derive(Deserialize, Clone)]
struct OpenAiToolCall {
    id: String,
    function: OpenAiFunctionCall,
}

#[derive(Deserialize, Clone)]
struct OpenAiFunctionCall {
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
struct ChatPromptTokensDetails {
    cached_tokens: Option<u32>,
}

#[derive(Deserialize)]
struct ChatUsage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    prompt_cache_hit_tokens: Option<u32>,
    cache_read_input_tokens: Option<u32>,
    prompt_tokens_details: Option<ChatPromptTokensDetails>,
}

impl ChatUsage {
    fn into_token_usage(self) -> TokenUsage {
        let cached = self
            .prompt_tokens_details
            .and_then(|d| d.cached_tokens)
            .or(self.prompt_cache_hit_tokens)
            .or(self.cache_read_input_tokens)
            .unwrap_or(0);
        TokenUsage {
            input_tokens: self.prompt_tokens.unwrap_or(0),
            cached_tokens: cached,
            output_tokens: self.completion_tokens.unwrap_or(0),
        }
    }
}

#[async_trait]
impl LlmSeam for OpenAiCompatibleLlm {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        let tier_cfg = self.config_for_tier(input.tier);
        let mut messages = Vec::new();
        let system_content = if input.prompt.low_freq_memory_block.trim().is_empty() {
            input.prompt.static_prefix.clone()
        } else {
            format!(
                "{}\n\n<memory_index>\n{}\n</memory_index>",
                input.prompt.static_prefix, input.prompt.low_freq_memory_block
            )
        };
        messages.push(serde_json::json!({ "role": "system", "content": system_content }));

        for turn in &input.prompt.transcript_turns {
            messages.push(serde_json::json!({ "role": turn.role, "content": turn.content }));
        }

        let tail_xml = if input.prompt.transient_tail.trim().is_empty() {
            None
        } else {
            Some(format!(
                "<runtime_context_readonly>\n{}\n</runtime_context_readonly>",
                input.prompt.transient_tail
            ))
        };

        if !input.media.is_empty() {
            // Multimodal OpenAI content array on the final user message (for `LlmTier::Vision`)
            let mut parts: Vec<serde_json::Value> = Vec::new();
            let existing_user = if messages
                .last()
                .is_some_and(|m| m["role"] == "user" && m["content"].is_string())
            {
                let popped = messages.pop().unwrap();
                popped["content"].as_str().unwrap_or_default().to_string()
            } else {
                String::new()
            };
            let combined_text = match (existing_user.is_empty(), tail_xml) {
                (false, Some(t)) => format!("{existing_user}\n\n{t}"),
                (false, None) => existing_user,
                (true, Some(t)) => t,
                (true, None) => "Inspect the attached image(s).".to_string(),
            };
            parts.push(serde_json::json!({ "type": "text", "text": combined_text }));
            for media in &input.media {
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": { "url": media.data_or_url },
                }));
            }
            messages.push(serde_json::json!({ "role": "user", "content": parts }));
        } else if let Some(tail_xml) = tail_xml
            && let Some(last) = messages.last_mut()
        {
            if last["role"] == "user" {
                let existing = last["content"].as_str().unwrap_or_default();
                last["content"] = serde_json::json!(format!("{existing}\n\n{tail_xml}"));
            } else {
                messages.push(serde_json::json!({ "role": "user", "content": tail_xml }));
            }
        }

        let body = serde_json::json!({
            "model": tier_cfg.model,
            "temperature": tier_cfg.temperature,
            "max_tokens": input.max_tokens,
            "messages": messages,
        });

        let req = self
            .client_for_tier(input.tier)
            .post(&tier_cfg.endpoint)
            .bearer_auth(&tier_cfg.api_key)
            .json(&body);

        // Wrap BOTH send() AND full response body json() inside cancel select so Barge-in cancels streaming/body wait!
        let parsed: ChatCompletionResp = tokio::select! {
            _ = input.cancel.cancelled() => return Err(SeamError::Cancelled),
            res = async {
                let resp = req.send().await.map_err(|e| SeamError::Llm(e.to_string()))?;
                if !resp.status().is_success() {
                    return Err(SeamError::Llm(format!("HTTP {} from LLM", resp.status())));
                }
                resp.json::<ChatCompletionResp>()
                    .await
                    .map_err(|e| SeamError::Llm(e.to_string()))
            } => res?,
        };
        let text = parsed
            .choices
            .first()
            .and_then(|c| c.message.content.clone())
            .unwrap_or_default();
        let usage = parsed
            .usage
            .map_or_else(TokenUsage::default, ChatUsage::into_token_usage);
        Ok(GenerateTextOutput { text, usage })
    }

    async fn run_tool_loop(&self, input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
        let tier_cfg = self.config_for_tier(LlmTier::Strong);
        let defs = input.executor.definitions(input.effective_tier);
        let tools_json: Vec<serde_json::Value> = defs
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_schema,
                    }
                })
            })
            .collect();

        let mut messages = vec![
            serde_json::json!({ "role": "system", "content": input.system_prompt }),
            serde_json::json!({ "role": "user", "content": input.goal }),
        ];

        let ctx = ToolCallContext {
            active_scope: input.active_scope,
            channel_id: input.channel_id,
            trigger_event_id: input.trigger_event_id,
            requester_id: input.requester_id,
            effective_tier: input.effective_tier,
        };

        let max_steps = input.max_steps.clamp(1, 12);
        let mut total_usage = TokenUsage::default();
        let mut tools_called = Vec::new();
        let mut last_text = String::new();

        for step in 0..max_steps {
            if input.cancel.is_cancelled() {
                return Err(SeamError::Cancelled);
            }
            let mut body = serde_json::json!({
                "model": tier_cfg.model,
                "temperature": tier_cfg.temperature,
                "max_tokens": input.max_tokens,
                "messages": messages,
            });
            if !tools_json.is_empty() {
                body["tools"] = serde_json::Value::Array(tools_json.clone());
                body["tool_choice"] = serde_json::json!("auto");
            }

            let req = self
                .client_for_tier(LlmTier::Strong)
                .post(&tier_cfg.endpoint)
                .bearer_auth(&tier_cfg.api_key)
                .json(&body);

            let parsed: ChatCompletionResp = tokio::select! {
                _ = input.cancel.cancelled() => return Err(SeamError::Cancelled),
                res = async {
                    let resp = req.send().await.map_err(|e| SeamError::Llm(e.to_string()))?;
                    if !resp.status().is_success() {
                        return Err(SeamError::Llm(format!("HTTP {} from LLM tool loop", resp.status())));
                    }
                    resp.json::<ChatCompletionResp>()
                        .await
                        .map_err(|e| SeamError::Llm(e.to_string()))
                } => res?,
            };

            if let Some(u) = parsed.usage {
                let tu = u.into_token_usage();
                total_usage.input_tokens += tu.input_tokens;
                total_usage.cached_tokens += tu.cached_tokens;
                total_usage.output_tokens += tu.output_tokens;
            }

            let Some(choice) = parsed.choices.into_iter().next() else {
                break;
            };
            if let Some(ref c) = choice.message.content
                && !c.trim().is_empty()
            {
                last_text = c.clone();
            }

            let calls = choice.message.tool_calls.unwrap_or_default();
            if calls.is_empty() {
                return Ok(ToolLoopOutput {
                    text: last_text,
                    steps_used: step + 1,
                    tools_called,
                    usage: total_usage,
                });
            }

            // Record assistant message containing the requested tool_calls
            let raw_calls_json: Vec<serde_json::Value> = calls
                .iter()
                .map(|c| {
                    serde_json::json!({
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.function.name,
                            "arguments": c.function.arguments,
                        }
                    })
                })
                .collect();
            messages.push(serde_json::json!({
                "role": "assistant",
                "content": choice.message.content.unwrap_or_default(),
                "tool_calls": raw_calls_json,
            }));

            // Execute each tool through System-0-sandboxed `ToolExecutor`
            for call in calls {
                tools_called.push(call.function.name.clone());
                let args: serde_json::Value =
                    serde_json::from_str(&call.function.arguments).unwrap_or(serde_json::json!({}));
                let result_xml = match input
                    .executor
                    .execute(&call.function.name, args, &ctx, input.cancel.clone())
                    .await
                {
                    Ok(ok_str) => format!(
                        "<tool_result name=\"{}\">\n{}\n</tool_result>",
                        escape_xml_text(&call.function.name),
                        ok_str
                    ),
                    Err(err_str) => format!(
                        "<tool_error name=\"{}\">{}</tool_error>",
                        escape_xml_text(&call.function.name),
                        escape_xml_text(&err_str)
                    ),
                };
                messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result_xml,
                }));
            }
        }

        Ok(ToolLoopOutput {
            text: last_text,
            steps_used: max_steps,
            tools_called,
            usage: total_usage,
        })
    }
}

/// Offline zero-cost Mock LLM for deterministic V0/V1 local simulation & golden evals.
pub struct MockFastLlm;

#[async_trait]
impl LlmSeam for MockFastLlm {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        let last_user = input
            .prompt
            .transcript_turns
            .iter()
            .rev()
            .find(|t| t.role == "user")
            .map(|t| t.content.as_str())
            .unwrap_or("");
        let is_somber = input.prompt.transient_tail.contains("somber");

        let reply = if input.tier == LlmTier::Vision && !input.media.is_empty() {
            "看到你发的图了，里面像是一段终端报错日志，重点看最后两行栈信息就行。".to_string()
        } else if input.tier == LlmTier::Strong && last_user.contains("代码") {
            "```rust\nfn main() { println!(\"ok\"); }\n```".to_string()
        } else if input.tier == LlmTier::Strong {
            serde_json::json!({
                "conclusion": "核实好了，核心参数以官方文档为准。",
                "exact_anchors": ["v1.54.1", "https://tokio.rs"]
            })
            .to_string()
        } else if input.prompt.transient_tail.contains("[慢脑核实结论]") {
            let anchors = input
                .prompt
                .transient_tail
                .lines()
                .find(|l| l.starts_with("[必须原字保留的精确锚点]:"))
                .map(|l| l.trim_start_matches("[必须原字保留的精确锚点]:").trim())
                .unwrap_or("");
            if anchors.is_empty() {
                "刚帮你查了一圈，结论已经核实好了。".to_string()
            } else {
                format!("刚帮你查了一下，关键信息是 {anchors}，你可以直接照这个看。")
            }
        } else if is_somber {
            "抱抱，这种事确实很难受，我在呢，想聊或者想静静都可以。".to_string()
        } else if last_user.contains("记住") || last_user.contains("过敏") {
            "记下了，放心吧不会忘的。".to_string()
        } else if input.prompt.transient_tail.contains("[按需召回]") {
            "刚翻了下印象，之前好像提过这事儿，你要我再细看下吗？".to_string()
        } else {
            "哈哈确实，我也刚刷到这事。".to_string()
        };

        Ok(GenerateTextOutput {
            text: reply,
            usage: TokenUsage {
                input_tokens: 120,
                cached_tokens: 80,
                output_tokens: 18,
            },
        })
    }
}

/// Owned RAII guard releasing `SlowBrainBudgetGuard`'s per-scope concurrency slot
/// even across detached async tasks, early `?` returns, cancellations, or panics!
pub struct OwnedSlowSlotGuard {
    budget: Arc<Mutex<SlowBrainBudgetGuard>>,
    scope: ActiveScope,
}

impl Drop for OwnedSlowSlotGuard {
    fn drop(&mut self) {
        self.budget
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release(&self.scope);
    }
}

/// Deferred slow-brain job returned when `defer_slow_worker = true`, enabling `AgentRuntime`
/// to release the fast-chat `InFlightGuard` immediately and run `SlowWorker` in the background.
pub struct PendingSlowTask {
    pub scope: ActiveScope,
    pub channel_id: String,
    pub primary_event_id: String,
    pub primary_actor_id: String,
    pub now_ts: i64,
    pub persist_events: bool,
    pub updated_tempo_tag: RoomTempoTag,
    pub task_input: SlowTaskInput,
    pub zone1_prefix: String,
    pub low_freq_memory_block: String,
    pub tail_parts: Vec<String>,
    pub as_of_seq: Option<i64>,
    pub unpersisted_frame_block: Option<String>,
    pub gate_action: GateAction,
    pub decision_provider: String,
    pub decision_latency_ms: u64,
    pub degraded_reason: Option<DegradedReason>,
    pub salience: f64,
    _slow_slot_guard: Option<OwnedSlowSlotGuard>,
}

impl std::fmt::Debug for PendingSlowTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingSlowTask")
            .field("task_id", &self.task_input.task_id)
            .field("scope", &self.scope)
            .field("is_artifact", &self.task_input.is_artifact)
            .finish()
    }
}

#[derive(Debug)]
pub struct TurnOutcome {
    pub gate_action: GateAction,
    pub decision_provider: String,
    pub decision_latency_ms: u64,
    pub degraded_reason: Option<DegradedReason>,
    pub outbound: Option<OutboundAction>,
    pub salience: f64,
    pub token_usage: Option<TokenUsage>,
    pub pending_slow_task: Option<PendingSlowTask>,
}

const MAX_DRIFT_STATE_ENTRIES: usize = 4_096;

type DriftStateMap = HashMap<String, (u32, Option<String>, i64)>;

/// Main Social Engine tying System 0 + System 1 + System 2 (VoiceFast / WorkerStrong / Vision) + PersonaRegistry together.
/// Offloads all SQLite & disk IO via `tokio::task::spawn_blocking` to keep async workers unblocked.
pub struct SocialEngine {
    pub firewall: ScopeFirewall,
    pub memory: Arc<ScopedMemoryStore>,
    pub decision_router: Arc<DecisionRouter>,
    pub llm: Arc<dyn LlmSeam>,
    pub slow_worker: SlowWorker,
    pub persona: Arc<PersonaRegistry>,
    pub forbidden_canaries: Vec<String>,
    pub slow_gate_min_prob: f64,
    pub slow_gate_max_entropy: f64,
    pub provider_slow_gate_thresholds: HashMap<String, (f64, f64)>,
    pub provider_vision_thresholds: HashMap<String, f64>,
    pub fast_max_output_tokens: u32,
    pub voiced_max_output_tokens: u32,
    loop_guard: Mutex<SingleActorLoopGuard>,
    slow_budget: Arc<Mutex<SlowBrainBudgetGuard>>,
    /// Per-scope `(reply_turn_count, pending_next_turn_corrective, last_ts)` for Depth-0 Zone 4 drift anchoring.
    persona_drift_state: Mutex<DriftStateMap>,
}

impl SocialEngine {
    pub fn new(
        firewall: ScopeFirewall,
        memory: Arc<ScopedMemoryStore>,
        decision_router: Arc<DecisionRouter>,
        llm: Arc<dyn LlmSeam>,
        static_persona: String,
    ) -> Self {
        let slow_worker = SlowWorker::new(firewall.clone(), Arc::clone(&memory), Arc::clone(&llm));
        let persona = Arc::new(PersonaRegistry::neutral_fallback(static_persona));
        Self {
            firewall,
            memory,
            decision_router,
            llm,
            slow_worker,
            persona,
            forbidden_canaries: Vec::new(),
            slow_gate_min_prob: 0.78,
            slow_gate_max_entropy: 0.55,
            provider_slow_gate_thresholds: HashMap::new(),
            provider_vision_thresholds: HashMap::new(),
            fast_max_output_tokens: 240,
            voiced_max_output_tokens: 320,
            loop_guard: Mutex::new(SingleActorLoopGuard::default()),
            slow_budget: Arc::new(Mutex::new(SlowBrainBudgetGuard::default())),
            persona_drift_state: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_persona(mut self, persona: PersonaRegistry) -> Self {
        self.persona = Arc::new(persona);
        self
    }

    pub fn with_canaries(mut self, canaries: Vec<String>) -> Self {
        self.forbidden_canaries = canaries;
        self
    }

    pub fn with_slow_gate_thresholds(mut self, min_prob: f64, max_entropy: f64) -> Self {
        self.slow_gate_min_prob = min_prob;
        self.slow_gate_max_entropy = max_entropy;
        self
    }

    pub fn with_provider_slow_gate_thresholds(
        mut self,
        thresholds: HashMap<String, (f64, f64)>,
    ) -> Self {
        self.provider_slow_gate_thresholds = thresholds;
        self
    }

    pub fn with_provider_vision_thresholds(mut self, thresholds: HashMap<String, f64>) -> Self {
        self.provider_vision_thresholds = thresholds;
        self
    }

    pub fn with_fast_max_output_tokens(mut self, max_tokens: u32) -> Self {
        self.fast_max_output_tokens = max_tokens.clamp(64, 2_048);
        self
    }

    pub fn with_search_config(mut self, search_cfg: Option<SearchApiConfig>) -> Self {
        self.slow_worker = self.slow_worker.with_search_config(search_cfg);
        self
    }

    pub fn with_max_tool_steps(mut self, steps: usize) -> Self {
        self.slow_worker = self.slow_worker.with_max_tool_steps(steps);
        self
    }

    /// Synchronous convenience entry point: executes slow-brain tasks inline before returning.
    /// Used by Single-Turn Golden Snapshot evals, direct CLI tests, and unit tests.
    pub async fn handle_frame(
        &self,
        frame: &EventFrame,
        as_of_seq: Option<i64>,
        persist_events: bool,
        cancel: CancellationToken,
    ) -> Result<TurnOutcome, Box<dyn std::error::Error + Send + Sync>> {
        self.handle_frame_dispatch(frame, as_of_seq, persist_events, false, cancel)
            .await
    }

    /// Runtime-aware entry point: when `defer_slow_worker = true`, returns `TurnOutcome.pending_slow_task`
    /// so `AgentRuntime` can release the fast-chat `InFlightGuard` and run `execute_pending_slow_task`
    /// asynchronously without stalling subsequent casual messages in the group.
    pub async fn handle_frame_dispatch(
        &self,
        frame: &EventFrame,
        as_of_seq: Option<i64>,
        persist_events: bool,
        defer_slow_worker: bool,
        cancel: CancellationToken,
    ) -> Result<TurnOutcome, Box<dyn std::error::Error + Send + Sync>> {
        let now_ts = frame.closed_at;

        // Stage 0.1: Persist inbound events, apply in-place Edits, or execute cascade Recalls inside spawn_blocking
        let mem = Arc::clone(&self.memory);
        let fw = self.firewall.clone();
        let frame_clone = frame.clone();
        let msg_seqs: Vec<i64> = tokio::task::spawn_blocking(
            move || -> Result<Vec<i64>, Box<dyn std::error::Error + Send + Sync>> {
                let mut seqs = Vec::new();
                if persist_events {
                    for ev in &frame_clone.events {
                        if ev.kind == InboundEventKind::Recall {
                            if let Some(target) = ev.target_event_id.as_deref() {
                                mem.tombstone_recall(&frame_clone.scope, target, ev.ts)?;
                            }
                            continue;
                        }
                        if ev.kind == InboundEventKind::Edit
                            && let (Some(target), Some(new_text)) =
                                (ev.target_event_id.as_deref(), ev.text.as_deref())
                        {
                            let _ = mem.apply_message_edit(
                                &frame_clone.scope,
                                target,
                                &ev.actor_id,
                                new_text,
                            )?;
                        }
                        let eff_tier = fw.resolve_effective_tier(
                            &ev.platform,
                            &ev.actor_id,
                            ev.trust_tier,
                            &ev.scope,
                        );
                        let mut normalized = ev.clone();
                        normalized.trust_tier = eff_tier;
                        let s = mem.append_inbound_event(&normalized, 0.1)?;
                        if ev.kind == InboundEventKind::Message {
                            seqs.push(s);
                        }
                    }
                }
                Ok(seqs)
            },
        )
        .await??;

        let msg_events: Vec<_> = frame
            .events
            .iter()
            .filter(|e| e.kind == InboundEventKind::Message)
            .collect();
        if msg_events.is_empty() {
            return Ok(TurnOutcome {
                gate_action: GateAction::Ignore,
                decision_provider: "system0-no-message".to_string(),
                decision_latency_ms: 0,
                degraded_reason: None,
                outbound: None,
                salience: 0.1,
                token_usage: None,
                pending_slow_task: None,
            });
        }

        // Stage 0.2: Early cancel check
        if cancel.is_cancelled() {
            return Err(Box::new(SeamError::Cancelled));
        }

        // Stage 0.3: Offload ALL local DB/disk reads (pre-fetch, reply_to_bot check, affect state, latest seq)
        let active_actor_ids: Vec<String> = msg_events.iter().map(|e| e.actor_id.clone()).collect();
        let query_text: String = msg_events
            .iter()
            .filter_map(|e| e.text.as_deref())
            .collect::<Vec<_>>()
            .join(" ");
        let scope_c = frame.scope.clone();
        let ev_actor_pairs: Vec<(String, String, Option<String>)> = msg_events
            .iter()
            .map(|e| {
                (
                    e.actor_id.clone(),
                    e.actor_name.clone(),
                    e.reply_to_event_id.clone(),
                )
            })
            .collect();
        let query_for_recall = query_text.clone();
        let mem2 = Arc::clone(&self.memory);
        let scope_mask = self.persona.load_scope_mask(&frame.scope);
        let (
            injected,
            pre_recalled,
            raw_tempo,
            raw_active_stances,
            recent_bot_replies,
            reply_to_bot_flags,
            scope_latest_seq,
        ) = tokio::task::spawn_blocking(
            move || -> Result<_, Box<dyn std::error::Error + Send + Sync>> {
                let injected = mem2.get_injected_context(&scope_c, as_of_seq, &active_actor_ids)?;
                let pre_recalled = mem2.recall(&scope_c, &query_for_recall, as_of_seq, 3)?;
                let tempo = mem2.load_room_tempo(&scope_c, now_ts)?;
                let latest_seq = mem2.latest_scope_seq(&scope_c)?;
                // Deduplicate active stances by `actor_id` (not mutable nickname!) preserving order
                let mut stances: Vec<(String, String, ActorStance)> = Vec::new();
                let mut rtb_flags = Vec::with_capacity(ev_actor_pairs.len());
                for (aid, aname, reply_id) in &ev_actor_pairs {
                    if !stances.iter().any(|(existing_id, _, _)| existing_id == aid)
                        && let Some(st) = mem2.load_actor_stance(&scope_c, aid)?
                    {
                        stances.push((aid.clone(), aname.clone(), st));
                    }
                    let is_bot_reply = match reply_id.as_deref() {
                        Some(rid) => mem2.is_reply_to_bot(&scope_c, rid)?,
                        None => false,
                    };
                    rtb_flags.push(is_bot_reply);
                }
                let recent_replies =
                    mem2.count_recent_bot_replies(&scope_c, now_ts - 3 * 60_000)?;
                Ok((
                    injected,
                    pre_recalled,
                    tempo,
                    stances,
                    recent_replies,
                    rtb_flags,
                    latest_seq,
                ))
            },
        )
        .await??;

        let last_seq = msg_seqs
            .last()
            .copied()
            .or(as_of_seq)
            .unwrap_or(scope_latest_seq);

        // Apply pure dual-clock lazy decay immediately on read so stale `RoomTempo` / `ActorStance`
        // NEVER persist indefinitely across neutral follow-up messages!
        let is_group = frame.scope.is_group();
        let tempo = decay_room_tempo(&raw_tempo, is_group, now_ts, last_seq);
        let mut active_stances: Vec<(String, String, ActorStance)> = raw_active_stances
            .into_iter()
            .map(|(aid, aname, st)| {
                let decayed = decay_actor_stance(&st, is_group, now_ts, last_seq);
                (aid, aname, decayed)
            })
            .collect();

        let effective_tiers: Vec<TrustTier> = msg_events
            .iter()
            .map(|e| {
                self.firewall.resolve_effective_tier(
                    &e.platform,
                    &e.actor_id,
                    e.trust_tier,
                    &e.scope,
                )
            })
            .collect();
        let highest_tier = effective_tiers
            .iter()
            .copied()
            .max()
            .unwrap_or(TrustTier::Unknown);

        // Select `primary_ev` by priority `(tier >= Member, addresses_bot, tier)` breaking ties by latest,
        // so an UNKNOWN troll with `@martin` NEVER hijacks an Owner/Member frame or slow-brain delegation!
        let mut primary_idx = msg_events.len() - 1;
        let mut best_prio = (false, false, TrustTier::Bot);
        for (idx, ((ev, &rtb), &tier)) in msg_events
            .iter()
            .zip(reply_to_bot_flags.iter())
            .zip(effective_tiers.iter())
            .enumerate()
        {
            let prio = (tier >= TrustTier::Member, ev.mentions_bot || rtb, tier);
            if prio >= best_prio {
                best_prio = prio;
                primary_idx = idx;
            }
        }
        let primary_ev = msg_events[primary_idx];
        let primary_tier = effective_tiers[primary_idx];
        let mentions_bot = msg_events
            .iter()
            .zip(reply_to_bot_flags.iter())
            .any(|(e, &rtb)| e.mentions_bot || rtb);

        // Observe speakers & check read-only loop cooldown on the resolved `primary_ev`
        // (eval/dry-run mode `persist_events == false` stays strictly side-effect-free!)
        let cooled_down = if persist_events {
            let mut guard = self.loop_guard.lock().unwrap_or_else(|e| e.into_inner());
            for ev in &msg_events {
                guard.observe_speaker(&frame.scope, &ev.actor_id);
            }
            guard.is_cooled_down(&frame.scope, &primary_ev.actor_id, now_ts)
        } else {
            false
        };
        if cooled_down {
            return Ok(TurnOutcome {
                gate_action: GateAction::Ignore,
                decision_provider: "system0-loop-guard".to_string(),
                decision_latency_ms: 0,
                degraded_reason: None,
                outbound: None,
                salience: 0.1,
                token_usage: None,
                pending_slow_task: None,
            });
        }

        // Build `slow_goal` and `trusted_urls` STRICTLY from `effective_tier >= Member` events
        // (blocks UNKNOWN users from smuggling malicious task instructions or URLs into a Member's debounce frame!)
        let mut trusted_urls = Vec::new();
        let mut slow_goal_parts = Vec::new();
        for (ev, &eff_tier) in msg_events.iter().zip(effective_tiers.iter()) {
            if eff_tier >= TrustTier::Member
                && let Some(txt) = ev.text.as_deref()
            {
                if !txt.trim().is_empty() {
                    slow_goal_parts.push(txt);
                }
                for u in extract_http_urls(txt, 2) {
                    if trusted_urls.len() < 2 && !trusted_urls.contains(&u) {
                        trusted_urls.push(u);
                    }
                }
            }
        }
        let slow_goal = slow_goal_parts.join("\n");

        // Collect <=512px image attachments for conditional `inspect_vision`
        let media: Vec<DecisionMediaPart> = msg_events
            .iter()
            .flat_map(|e| e.attachments.iter())
            .filter(|a| matches!(a.kind, AttachmentKind::Image | AttachmentKind::Sticker))
            .filter_map(|a| {
                Some(DecisionMediaPart {
                    phash: a.phash.clone().unwrap_or_default(),
                    mime_type: a
                        .mime_type
                        .clone()
                        .unwrap_or_else(|| "image/jpeg".to_string()),
                    data_or_url: a.url.clone().or_else(|| a.local_path.clone())?,
                })
            })
            .take(2)
            .collect();

        // Pre-compute baseline gate modulation using freshly decayed `tempo` and `active_stances`
        let stance_slice: Vec<_> = active_stances.iter().map(|(_, _, s)| s.clone()).collect();
        let pre_modulation = compute_gate_modulation(
            &tempo,
            &stance_slice,
            highest_tier,
            mentions_bot,
            false,
            recent_bot_replies,
        );

        // Stage 1: Single batched multi-question DecisionSeam.evaluate (respecting router's configured `liveDeadlineMs`!)
        let mut trusted_meta = HashMap::new();
        trusted_meta.insert(
            "room_tempo".to_string(),
            serde_json::json!(format!("{}({})", tempo.tag.as_str(), tempo.level.value())),
        );
        trusted_meta.insert(
            "has_pre_recalled".to_string(),
            serde_json::json!(
                !pre_recalled.wiki_chunks.is_empty()
                    || !pre_recalled.transcript_excerpts.is_empty()
            ),
        );

        let dec_ctx = DecisionContext {
            scope: frame.scope.clone(),
            trusted_meta,
            untrusted_events: msg_events
                .iter()
                .zip(reply_to_bot_flags.iter())
                .map(|(e, &rtb)| UntrustedEventSummary {
                    event_id: e.event_id.clone(),
                    actor_id: e.actor_id.clone(),
                    trust_tier: self.firewall.resolve_effective_tier(
                        &e.platform,
                        &e.actor_id,
                        e.trust_tier,
                        &e.scope,
                    ),
                    mentions_bot: e.mentions_bot,
                    reply_to_bot: rtb,
                    text: e.text.clone(),
                })
                .collect(),
            media: media.clone(),
            candidate_draft: None,
        };

        let mut questions = vec![
            DecisionQuestion::Choice {
                name: "gate_action".to_string(),
                instruction: "Choose exactly one social action: IGNORE, REACT_EMOJI, REPLY_FAST (quick chat), DELEGATE_TASK (search/reasoning), or DELEGATE_ARTIFACT (full code/config block).".to_string(),
                options: vec![
                    "IGNORE".into(),
                    "REACT_EMOJI".into(),
                    "REPLY_FAST".into(),
                    "DELEGATE_TASK".into(),
                    "DELEGATE_ARTIFACT".into(),
                ],
                option_descriptions: HashMap::new(),
                calibration_key: Some("gate.action".to_string()),
            },
            DecisionQuestion::Predicate {
                name: "use_memory".to_string(),
                condition: "Does this message reference past events, inside jokes, or user facts?".to_string(),
                calibration_key: Some("gate.use_memory".to_string()),
            },
            DecisionQuestion::Predicate {
                name: "is_urgent_or_task".to_string(),
                condition: "Is this an explicit help, troubleshooting, or urgent task request?".to_string(),
                calibration_key: Some("gate.is_urgent".to_string()),
            },
            DecisionQuestion::Choice {
                name: "tempo_delta".to_string(),
                instruction: "Classify the room atmosphere shift.".to_string(),
                options: vec!["neutral".into(), "lively".into(), "warm".into(), "somber".into(), "quiet".into()],
                option_descriptions: HashMap::new(),
                calibration_key: None,
            },
            DecisionQuestion::Choice {
                name: "stance_delta".to_string(),
                instruction: "Classify the speaker's attitude toward the bot or topic.".to_string(),
                options: vec!["neutral".into(), "warm".into(), "playful".into(), "somber".into(), "guarded".into(), "annoyed".into()],
                option_descriptions: HashMap::new(),
                calibration_key: None,
            },
            DecisionQuestion::Score {
                name: "salience".to_string(),
                rubric: "How important is this message for long-term memory? (1.0 only for explicit remember/allergy/promise)".to_string(),
                levels: vec![
                    OrdinalLevel { id: "NOISE".into(), label: "Chatter".into(), value: 0.1 },
                    OrdinalLevel { id: "NOTABLE".into(), label: "Notable".into(), value: 0.5 },
                    OrdinalLevel { id: "MAJOR".into(), label: "Life event".into(), value: 0.9 },
                    OrdinalLevel { id: "EXPLICIT".into(), label: "Explicit remember".into(), value: 1.0 },
                ],
                calibration_key: None,
            },
        ];

        // Dynamically include `inspect_vision` ONLY when the frame actually has image attachments
        if !media.is_empty() {
            questions.push(DecisionQuestion::Predicate {
                name: "inspect_vision".to_string(),
                condition: "Does the attached image contain an error screenshot, document, or question requiring deep vision inspection?".to_string(),
                calibration_key: Some("gate.inspect_vision".to_string()),
            });
        }

        let mut logit_biases = HashMap::new();
        logit_biases.insert(
            "gate_action".to_string(),
            LogitBias::Scalar(pre_modulation.gate_bias),
        );

        let dec_out = self
            .decision_router
            .evaluate(DecisionEvalInput {
                context: dec_ctx,
                questions,
                logit_biases,
                deadline: None, // Honor DecisionRouter's configured `liveDeadlineMs`
                cancel: cancel.clone(),
            })
            .await?;

        let is_urgent_or_task = matches!(
            dec_out.answers.get("is_urgent_or_task"),
            Some(DecisionAnswer::Predicate {
                status: AnswerStatus::Ok,
                calibrated_probability,
                ..
            }) if *calibrated_probability >= 0.7
        );
        let final_modulation = compute_gate_modulation(
            &tempo,
            &stance_slice,
            highest_tier,
            mentions_bot,
            is_urgent_or_task,
            recent_bot_replies,
        );

        let (mut gate_action, gate_prob, gate_entropy) = match dec_out.answers.get("gate_action") {
            Some(DecisionAnswer::Choice {
                status: AnswerStatus::Ok,
                choice,
                calibrated_probabilities,
                entropy,
                ..
            }) => (
                GateAction::from_option(choice),
                calibrated_probabilities.get(choice).copied().unwrap_or(0.0),
                *entropy,
            ),
            // Fail-closed on Refused / Degraded / missing gate_action
            _ => (GateAction::Ignore, 0.0, 1.0),
        };
        if final_modulation.bypass_suppression && gate_action == GateAction::Ignore {
            gate_action = GateAction::ReplyFast;
        }

        // Resolve per-provider slow-gate thresholds for the provider that actually served Stage 1
        let (slow_min_prob, slow_max_entropy) = self
            .provider_slow_gate_thresholds
            .get(&dec_out.provider_used)
            .copied()
            .unwrap_or((self.slow_gate_min_prob, self.slow_gate_max_entropy));

        // System 0 Hard Gate before ANY slow-brain delegation (TrustTier + Prob + Entropy + Non-Empty Goal + Dual-Layer Budget)
        // Owned RAII `OwnedSlowSlotGuard` guarantees `release()` ALWAYS runs even across detached async tasks or errors!
        let mut slow_slot_guard: Option<OwnedSlowSlotGuard> = None;
        if matches!(
            gate_action,
            GateAction::DelegateTask | GateAction::DelegateArtifact
        ) {
            let confidence_ok = gate_prob >= slow_min_prob
                && gate_entropy < slow_max_entropy
                && !slow_goal.trim().is_empty();
            let budget_ok = if confidence_ok {
                if persist_events {
                    let mut bg = self.slow_budget.lock().unwrap_or_else(|e| e.into_inner());
                    bg.try_acquire(&frame.scope, &primary_ev.actor_id, primary_tier, now_ts)
                        .is_ok()
                } else {
                    // Eval / dry-run stays strictly side-effect-free!
                    let bg = self.slow_budget.lock().unwrap_or_else(|e| e.into_inner());
                    bg.can_acquire(&frame.scope, &primary_ev.actor_id, primary_tier, now_ts)
                        .is_ok()
                }
            } else {
                false
            };
            if budget_ok {
                if persist_events {
                    slow_slot_guard = Some(OwnedSlowSlotGuard {
                        budget: Arc::clone(&self.slow_budget),
                        scope: frame.scope.clone(),
                    });
                }
            } else {
                // Gracefully degrade to VoiceFast rather than burning expensive slow-brain budget
                gate_action = GateAction::ReplyFast;
            }
        }

        // Multimodal Vision gate: inspect `inspect_vision` answer against provider threshold
        // (and validate every media URL through Anti-SSRF before ever handing it to `LlmTier::Vision`!).
        let vision_threshold = self
            .provider_vision_thresholds
            .get(&dec_out.provider_used)
            .copied()
            .unwrap_or(0.78);
        let inspect_vision_triggered = !media.is_empty()
            && matches!(
                dec_out.answers.get("inspect_vision"),
                Some(DecisionAnswer::Predicate {
                    status: AnswerStatus::Ok,
                    calibrated_probability,
                    ..
                }) if *calibrated_probability >= vision_threshold
            );

        let salience = match dec_out.answers.get("salience") {
            Some(DecisionAnswer::Score {
                status: AnswerStatus::Ok,
                score,
                ..
            }) => *score,
            _ => 0.1,
        };

        // Advance deterministic RoomTempo + ActorStance ONLY from `AnswerStatus::Ok` answers!
        // Note: `tempo` and `active_stances` already reflect read-time lazy decay.
        let mut updated_tempo = tempo.clone();
        let tempo_choice = match dec_out.answers.get("tempo_delta") {
            Some(DecisionAnswer::Choice {
                status: AnswerStatus::Ok,
                choice,
                ..
            }) => RoomTempoTag::from_db(choice),
            _ => RoomTempoTag::Neutral,
        };
        if tempo_choice != RoomTempoTag::Neutral {
            updated_tempo = next_room_tempo(
                &raw_tempo,
                &TempoDelta {
                    tag: tempo_choice,
                    step: 1,
                },
                highest_tier,
                is_group,
                now_ts,
                last_seq,
            );
        }

        let stance_choice = match dec_out.answers.get("stance_delta") {
            Some(DecisionAnswer::Choice {
                status: AnswerStatus::Ok,
                choice,
                ..
            }) => ActorStanceTag::from_db(choice),
            _ => ActorStanceTag::Neutral,
        };
        let mut new_stance_opt = None;
        if stance_choice != ActorStanceTag::Neutral {
            // Lookup & update strictly by immutable `actor_id` and pass `primary_tier` (NEVER highest_tier!)
            let existing_idx = active_stances
                .iter()
                .position(|(aid, _, _)| aid == &primary_ev.actor_id);
            let prev_st = existing_idx.map(|idx| &active_stances[idx].2);
            let reason = match stance_choice {
                ActorStanceTag::Somber => StanceReason::Grief,
                ActorStanceTag::Annoyed | ActorStanceTag::Guarded => StanceReason::Conflict,
                _ => StanceReason::Banter,
            };
            let new_st = next_actor_stance(
                prev_st,
                &StanceDelta {
                    tag: stance_choice,
                    step: 1,
                    reason,
                },
                primary_tier,
                is_group,
                now_ts,
                last_seq,
                &primary_ev.event_id,
                primary_ev.text.as_deref().unwrap_or(""),
            );
            if let Some(idx) = existing_idx {
                active_stances[idx] = (
                    primary_ev.actor_id.clone(),
                    primary_ev.actor_name.clone(),
                    new_st.clone(),
                );
            } else {
                active_stances.push((
                    primary_ev.actor_id.clone(),
                    primary_ev.actor_name.clone(),
                    new_st.clone(),
                ));
            }
            new_stance_opt = Some(new_st);
        }

        if cancel.is_cancelled() {
            return Err(Box::new(SeamError::Cancelled));
        }

        if persist_events {
            let mem3 = Arc::clone(&self.memory);
            let scope_c = frame.scope.clone();
            let tempo_to_save = updated_tempo.clone();
            let stance_to_save = new_stance_opt.clone();
            let primary_actor = primary_ev.actor_id.clone();
            let seqs_to_tag = msg_seqs.clone();
            tokio::task::spawn_blocking(
                move || -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                    for s in seqs_to_tag {
                        mem3.update_event_salience(s, salience)?;
                    }
                    if tempo_choice != RoomTempoTag::Neutral {
                        mem3.save_room_tempo(&scope_c, &tempo_to_save)?;
                    }
                    if let Some(st) = stance_to_save {
                        mem3.save_actor_stance(&scope_c, &primary_actor, &st)?;
                    }
                    Ok(())
                },
            )
            .await??;
        }

        if cancel.is_cancelled() {
            return Err(Box::new(SeamError::Cancelled));
        }

        match gate_action {
            GateAction::Ignore => {
                log_turn_telemetry(
                    &frame.scope,
                    gate_action,
                    &dec_out.provider_used,
                    dec_out.latency_ms,
                    dec_out.degraded_reason,
                    None,
                );
                Ok(TurnOutcome {
                    gate_action,
                    decision_provider: dec_out.provider_used,
                    decision_latency_ms: dec_out.latency_ms,
                    degraded_reason: dec_out.degraded_reason,
                    outbound: None,
                    salience,
                    token_usage: None,
                    pending_slow_task: None,
                })
            }
            GateAction::ReactEmoji => {
                log_turn_telemetry(
                    &frame.scope,
                    gate_action,
                    &dec_out.provider_used,
                    dec_out.latency_ms,
                    dec_out.degraded_reason,
                    None,
                );
                Ok(TurnOutcome {
                    gate_action,
                    decision_provider: dec_out.provider_used,
                    decision_latency_ms: dec_out.latency_ms,
                    degraded_reason: dec_out.degraded_reason,
                    outbound: Some(OutboundAction::Reaction {
                        scope: frame.scope.clone(),
                        channel_id: frame.channel_id.clone(),
                        target_event_id: primary_ev.event_id.clone(),
                        emoji: "👀".to_string(),
                    }),
                    salience,
                    token_usage: None,
                    pending_slow_task: None,
                })
            }
            GateAction::ReplyFast | GateAction::DelegateTask | GateAction::DelegateArtifact => {
                let use_memory = matches!(
                    dec_out.answers.get("use_memory"),
                    Some(DecisionAnswer::Predicate {
                        status: AnswerStatus::Ok,
                        calibrated_probability,
                        ..
                    }) if *calibrated_probability >= 0.5
                );
                let mut low_freq_memory_block = format!(
                    "### Self\n{}\n\n### Current Scope\n{}",
                    injected.self_index.trim(),
                    injected.scope_index.trim()
                );
                if let Some(mask) = scope_mask.as_deref() {
                    low_freq_memory_block.push_str(&format!("\n\n### Scope Social Mask\n{mask}"));
                }
                let zone1_prefix = self.persona.render_zone1(&frame.scope).to_string();

                let unpersisted_frame_block = if persist_events {
                    None
                } else {
                    let rendered: Vec<String> = msg_events
                        .iter()
                        .zip(effective_tiers.iter())
                        .map(|(ev, &tier)| {
                            let mut norm = (*ev).clone();
                            norm.trust_tier = tier;
                            format_escaped_msg_tag(&norm)
                        })
                        .collect();
                    if rendered.is_empty() {
                        None
                    } else {
                        Some(rendered.join("\n"))
                    }
                };

                // Escape ALL dynamic untrusted interpolations in Zone 4 to block XML boundary breakout!
                let mut tail_parts =
                    vec![format!("[粗粒度时间: {}]", coarse_15m_timestamp(now_ts))];
                let stance_display: Vec<(String, ActorStance)> = active_stances
                    .iter()
                    .map(|(_, name, st)| (name.clone(), st.clone()))
                    .collect();
                let affect_line = format_affect_tail(&updated_tempo, &stance_display);
                if !affect_line.is_empty() {
                    tail_parts.push(escape_xml_text(&affect_line));
                }
                if !injected.active_speaker_cards.is_empty() {
                    let safe_cards: Vec<String> = injected
                        .active_speaker_cards
                        .iter()
                        .map(|c| escape_xml_text(c))
                        .collect();
                    tail_parts.push(format!("[当前发言人画像]\n{}", safe_cards.join("\n")));
                }
                if !injected.intraday_highlights.is_empty() {
                    let hl: Vec<String> = injected
                        .intraday_highlights
                        .iter()
                        .map(|h| {
                            format!(
                                "- {}: {}",
                                escape_xml_text(&h.actor_name),
                                escape_xml_text(&h.text)
                            )
                        })
                        .collect();
                    tail_parts.push(format!("[日内待归档重点]\n{}", hl.join("\n")));
                }
                if use_memory
                    && (!pre_recalled.wiki_chunks.is_empty()
                        || !pre_recalled.transcript_excerpts.is_empty())
                {
                    let mut lines = Vec::new();
                    for w in &pre_recalled.wiki_chunks {
                        lines.push(format!(
                            "- [{}#{}] {}",
                            escape_xml_text(&w.filename),
                            escape_xml_text(&w.heading),
                            escape_xml_text(&w.excerpt)
                        ));
                    }
                    for t in &pre_recalled.transcript_excerpts {
                        lines.push(format!(
                            "- [ev:{}] {}: {}",
                            t.seq,
                            escape_xml_text(&t.actor_name),
                            escape_xml_text(&t.text)
                        ));
                    }
                    tail_parts.push(format!("[按需召回]\n{}", lines.join("\n")));
                }

                // Depth-0 Zone 4 Tail A-Anchor: peek (do NOT consume yet!) so Barge-in cancellation never loses
                // a pending `[CORRECTIVE]`, and `!persist_events` evals remain 100% side-effect-free.
                let (turn_num, pending_corr) = if persist_events {
                    let st = self
                        .persona_drift_state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    st.get(&frame.scope.to_key())
                        .map(|(cnt, corr, _)| (cnt.saturating_add(1), corr.clone()))
                        .unwrap_or((1, None))
                } else {
                    (0, None)
                };
                if let Some(anchor) = self
                    .persona
                    .zone4_tail_anchor(turn_num, pending_corr.as_deref())
                {
                    tail_parts.push(anchor);
                }

                if matches!(
                    gate_action,
                    GateAction::DelegateTask | GateAction::DelegateArtifact
                ) {
                    let pending = PendingSlowTask {
                        scope: frame.scope.clone(),
                        channel_id: frame.channel_id.clone(),
                        primary_event_id: primary_ev.event_id.clone(),
                        primary_actor_id: primary_ev.actor_id.clone(),
                        now_ts,
                        persist_events,
                        updated_tempo_tag: updated_tempo.tag,
                        task_input: SlowTaskInput {
                            task_id: format!("task-{}", uuid::Uuid::new_v4()),
                            scope: frame.scope.clone(),
                            channel_id: frame.channel_id.clone(),
                            trigger_event_id: primary_ev.event_id.clone(),
                            requester_id: primary_ev.actor_id.clone(),
                            effective_tier: primary_tier,
                            goal: slow_goal,
                            allowed_urls: trusted_urls,
                            is_artifact: gate_action == GateAction::DelegateArtifact,
                        },
                        zone1_prefix,
                        low_freq_memory_block,
                        tail_parts,
                        as_of_seq,
                        unpersisted_frame_block,
                        gate_action,
                        decision_provider: dec_out.provider_used.clone(),
                        decision_latency_ms: dec_out.latency_ms,
                        degraded_reason: dec_out.degraded_reason,
                        salience,
                        _slow_slot_guard: slow_slot_guard,
                    };

                    if defer_slow_worker {
                        return Ok(TurnOutcome {
                            gate_action,
                            decision_provider: dec_out.provider_used,
                            decision_latency_ms: dec_out.latency_ms,
                            degraded_reason: dec_out.degraded_reason,
                            outbound: None,
                            salience,
                            token_usage: None,
                            pending_slow_task: Some(pending),
                        });
                    }
                    return self.execute_pending_slow_task(pending, cancel).await;
                }

                // Fast / Vision single-call System 2 path (strictly <= 1 System 2 call per turn!)
                let mem4 = Arc::clone(&self.memory);
                let scope_c = frame.scope.clone();
                let mut transcript_turns = tokio::task::spawn_blocking(move || {
                    mem4.load_zone3_transcript_turns(&scope_c, 60, as_of_seq)
                })
                .await??;
                append_unpersisted_block(&mut transcript_turns, unpersisted_frame_block.as_deref());

                // Filter multimodal attachments through Anti-SSRF before passing to `LlmTier::Vision`
                let safe_vision_media = if inspect_vision_triggered {
                    self.filter_safe_vision_media(&media).await
                } else {
                    Vec::new()
                };
                let (gen_tier, gen_max_tokens) = if !safe_vision_media.is_empty() {
                    (LlmTier::Vision, self.voiced_max_output_tokens)
                } else {
                    (LlmTier::Fast, self.fast_max_output_tokens)
                };

                let prompt = FourZonePrompt {
                    static_prefix: zone1_prefix,
                    low_freq_memory_block,
                    transcript_turns,
                    transient_tail: tail_parts.join("\n\n"),
                };
                let out = self
                    .llm
                    .generate_text(GenerateTextInput {
                        tier: gen_tier,
                        prompt,
                        max_tokens: gen_max_tokens,
                        media: safe_vision_media,
                        cancel: cancel.clone(),
                    })
                    .await?;

                if cancel.is_cancelled() {
                    return Err(Box::new(SeamError::Cancelled));
                }

                let outbound = self
                    .finalize_and_persist_outbound(
                        &frame.scope,
                        &frame.channel_id,
                        &primary_ev.event_id,
                        &primary_ev.actor_id,
                        now_ts,
                        persist_events,
                        updated_tempo.tag,
                        &out.text,
                        false,
                        None,
                    )
                    .await?;

                log_turn_telemetry(
                    &frame.scope,
                    gate_action,
                    &dec_out.provider_used,
                    dec_out.latency_ms,
                    dec_out.degraded_reason,
                    Some(&out.usage),
                );

                Ok(TurnOutcome {
                    gate_action,
                    decision_provider: dec_out.provider_used,
                    decision_latency_ms: dec_out.latency_ms,
                    degraded_reason: dec_out.degraded_reason,
                    outbound,
                    salience,
                    token_usage: Some(out.usage),
                    pending_slow_task: None,
                })
            }
        }
    }

    /// Executes a previously deferred `PendingSlowTask` (either inline from `handle_frame`
    /// or asynchronously in a detached `AgentRuntime` task). Releases `OwnedSlowSlotGuard` automatically on drop.
    pub async fn execute_pending_slow_task(
        &self,
        mut pending: PendingSlowTask,
        cancel: CancellationToken,
    ) -> Result<TurnOutcome, Box<dyn std::error::Error + Send + Sync>> {
        let (raw_output_text, preserve_markdown, artifact_placeholder, total_usage) = match self
            .slow_worker
            .execute(pending.task_input.clone(), cancel.clone())
            .await?
        {
            SlowTaskOutput::DirectArtifact {
                content,
                compact_summary,
                usage,
            } => (content, true, Some(compact_summary), usage),
            SlowTaskOutput::FoldedTask { folded, usage } => {
                // Reload FRESH Zone 3 turns AFTER slow worker finishes so VoiceFast sees new group messages!
                let mem4 = Arc::clone(&self.memory);
                let scope_c = pending.scope.clone();
                let as_of = pending.as_of_seq;
                let mut fresh_turns = tokio::task::spawn_blocking(move || {
                    mem4.load_zone3_transcript_turns(&scope_c, 60, as_of)
                })
                .await??;
                append_unpersisted_block(
                    &mut fresh_turns,
                    pending.unpersisted_frame_block.as_deref(),
                );

                // VoiceFast voices the folded conclusion while preserving exact_anchors verbatim
                let mut anchor_note =
                    format!("[慢脑核实结论]\n{}", escape_xml_text(&folded.conclusion));
                if !folded.exact_anchors.is_empty() {
                    let safe_anchors: Vec<String> = folded
                        .exact_anchors
                        .iter()
                        .map(|a| escape_xml_text(a))
                        .collect();
                    anchor_note.push_str(&format!(
                        "\n[必须原字保留的精确锚点]: {}",
                        safe_anchors.join(" | ")
                    ));
                }
                pending.tail_parts.push(anchor_note);
                let voiced_prompt = FourZonePrompt {
                    static_prefix: pending.zone1_prefix.clone(),
                    low_freq_memory_block: pending.low_freq_memory_block.clone(),
                    transcript_turns: fresh_turns,
                    transient_tail: pending.tail_parts.join("\n\n"),
                };
                let out = self
                    .llm
                    .generate_text(GenerateTextInput {
                        tier: LlmTier::Fast,
                        prompt: voiced_prompt,
                        max_tokens: self.voiced_max_output_tokens,
                        media: Vec::new(),
                        cancel: cancel.clone(),
                    })
                    .await?;
                let merged_usage = TokenUsage {
                    input_tokens: usage.input_tokens + out.usage.input_tokens,
                    cached_tokens: usage.cached_tokens + out.usage.cached_tokens,
                    output_tokens: usage.output_tokens + out.usage.output_tokens,
                };
                (out.text, false, None, merged_usage)
            }
        };

        if cancel.is_cancelled() {
            return Err(Box::new(SeamError::Cancelled));
        }

        let outbound = self
            .finalize_and_persist_outbound(
                &pending.scope,
                &pending.channel_id,
                &pending.primary_event_id,
                &pending.primary_actor_id,
                pending.now_ts,
                pending.persist_events,
                pending.updated_tempo_tag,
                &raw_output_text,
                preserve_markdown,
                artifact_placeholder,
            )
            .await?;

        log_turn_telemetry(
            &pending.scope,
            pending.gate_action,
            &pending.decision_provider,
            pending.decision_latency_ms,
            pending.degraded_reason,
            Some(&total_usage),
        );

        Ok(TurnOutcome {
            gate_action: pending.gate_action,
            decision_provider: pending.decision_provider,
            decision_latency_ms: pending.decision_latency_ms,
            degraded_reason: pending.degraded_reason,
            outbound,
            salience: pending.salience,
            token_usage: Some(total_usage),
            pending_slow_task: None,
        })
    }

    async fn filter_safe_vision_media(
        &self,
        media: &[DecisionMediaPart],
    ) -> Vec<DecisionMediaPart> {
        let mut safe = Vec::new();
        for item in media {
            let trimmed = item.data_or_url.trim();
            if trimmed.starts_with("data:image/") && trimmed.contains(";base64,") {
                safe.push(item.clone());
            } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
                if self.firewall.assert_url_safe(trimmed).await.is_ok() {
                    safe.push(item.clone());
                } else {
                    tracing::warn!(url = %trimmed, "blocked unsafe image URL from Vision tier via Anti-SSRF");
                }
            }
        }
        safe
    }

    #[allow(clippy::too_many_arguments)]
    async fn finalize_and_persist_outbound(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        primary_event_id: &str,
        primary_actor_id: &str,
        now_ts: i64,
        persist_events: bool,
        tempo_tag: RoomTempoTag,
        raw_output_text: &str,
        preserve_markdown: bool,
        artifact_placeholder: Option<String>,
    ) -> Result<Option<OutboundAction>, Box<dyn std::error::Error + Send + Sync>> {
        let audit = self.persona.sanitize_and_audit_outbound(
            raw_output_text,
            scope,
            tempo_tag,
            &self.forbidden_canaries,
            preserve_markdown,
        );
        if persist_events {
            let mut st = self
                .persona_drift_state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let scope_key = scope.to_key();
            // Evict oldest 25% entries instead of wiping all active scopes at once
            if st.len() >= MAX_DRIFT_STATE_ENTRIES && !st.contains_key(&scope_key) {
                let mut by_ts: Vec<(String, i64)> =
                    st.iter().map(|(k, (_, _, ts))| (k.clone(), *ts)).collect();
                by_ts.sort_by_key(|(_, ts)| *ts);
                for (old_k, _) in by_ts.into_iter().take(MAX_DRIFT_STATE_ENTRIES / 4) {
                    st.remove(&old_k);
                }
            }
            let entry = st.entry(scope_key).or_insert((0, None, now_ts));
            entry.0 = entry.0.saturating_add(1);
            entry.1 = audit.drift.to_corrective_hint();
            entry.2 = now_ts;
        }
        let outbound = if let Some(text) = audit.text {
            // Record actual Bot reply in SingleActorLoopGuard ONLY when Bot actually speaks (and persist_events)!
            if persist_events {
                let mut guard = self.loop_guard.lock().unwrap_or_else(|e| e.into_inner());
                guard.record_bot_reply_to(scope, primary_actor_id, now_ts);
            }
            if persist_events {
                let mem5 = Arc::clone(&self.memory);
                let scope_c = scope.clone();
                let ch_c = channel_id.to_string();
                let reply_id = primary_event_id.to_string();
                let text_c = text.clone();
                let placeholder_opt = artifact_placeholder.clone();
                let reply_ts = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis() as i64;
                tokio::task::spawn_blocking(
                    move || -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                        if let Some(summary) = placeholder_opt {
                            mem5.append_bot_artifact_placeholder(
                                &scope_c,
                                &ch_c,
                                Some(&reply_id),
                                &summary,
                                reply_ts,
                            )?;
                        } else {
                            mem5.append_bot_reply(
                                &scope_c,
                                &ch_c,
                                Some(&reply_id),
                                &text_c,
                                reply_ts,
                            )?;
                        }
                        Ok(())
                    },
                )
                .await??;
            }
            Some(OutboundAction::Text {
                scope: scope.clone(),
                channel_id: channel_id.to_string(),
                text,
                reply_to_event_id: Some(primary_event_id.to_string()),
                typing_delay_ms: Some(400),
            })
        } else {
            None
        };
        Ok(outbound)
    }
}

fn append_unpersisted_block(turns: &mut Vec<ChatTurn>, block: Option<&str>) {
    let Some(block) = block else {
        return;
    };
    if let Some(last) = turns.last_mut()
        && last.role == "user"
    {
        last.content.push('\n');
        last.content.push_str(block);
    } else {
        turns.push(ChatTurn {
            role: "user".to_string(),
            content: block.to_string(),
        });
    }
}

fn log_turn_telemetry(
    scope: &ActiveScope,
    gate_action: GateAction,
    provider: &str,
    decision_latency_ms: u64,
    degraded_reason: Option<DegradedReason>,
    usage: Option<&TokenUsage>,
) {
    let (in_tok, cached_tok, out_tok, cache_pct) = match usage {
        Some(u) => {
            let pct = if u.input_tokens > 0 {
                (u.cached_tokens as f64 / u.input_tokens as f64) * 100.0
            } else {
                0.0
            };
            (u.input_tokens, u.cached_tokens, u.output_tokens, pct)
        }
        None => (0, 0, 0, 0.0),
    };
    tracing::info!(
        scope = %scope,
        gate = ?gate_action,
        decision_provider = %provider,
        decision_latency_ms,
        degraded = ?degraded_reason,
        input_tokens = in_tok,
        cached_tokens = cached_tok,
        cache_hit_pct = format_args!("{cache_pct:.1}%"),
        output_tokens = out_tok,
        "turn_complete"
    );
}

fn coarse_15m_timestamp(epoch_ms: i64) -> String {
    let secs = epoch_ms.div_euclid(1_000);
    let days = secs.div_euclid(86_400);
    let secs_of_day = secs.rem_euclid(86_400) as u32;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let rounded_min = (minute / 15) * 15;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{rounded_min:02} UTC")
}

/// Howard Hinnant's branch-free Euclidean algorithm converting Unix epoch days (`1970-01-01 = 0`)
/// to proleptic Gregorian `(year, month, day)` with zero external date-crate dependencies.
fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::seams::{DecisionEvalOutput, DecisionSeam};
    use crate::core::types::{
        AffectLevel, AttachmentRef, DecisionCapabilities, InboundEvent, Locality, TempoState,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    use tempfile::tempdir;

    struct AlwaysDelegateTaskDecision;

    #[async_trait]
    impl DecisionSeam for AlwaysDelegateTaskDecision {
        fn provider_id(&self) -> &str {
            "fake-delegate"
        }
        fn capabilities(&self) -> &DecisionCapabilities {
            static CAPS: DecisionCapabilities = DecisionCapabilities {
                supports_native_batch: true,
                max_batch_questions: 16,
                supports_vision: false,
                supports_structured_input: true,
                locality: Locality::InProcess,
            };
            &CAPS
        }
        async fn evaluate(
            &self,
            _input: DecisionEvalInput,
        ) -> Result<DecisionEvalOutput, SeamError> {
            let mut probs = HashMap::new();
            probs.insert("DELEGATE_TASK".into(), 0.95);
            probs.insert("IGNORE".into(), 0.05);
            let mut answers = HashMap::new();
            answers.insert(
                "gate_action".into(),
                DecisionAnswer::Choice {
                    status: AnswerStatus::Ok,
                    choice: "DELEGATE_TASK".into(),
                    raw_probabilities: probs.clone(),
                    calibrated_probabilities: probs,
                    entropy: 0.2,
                },
            );
            Ok(DecisionEvalOutput {
                answers,
                latency_ms: 1,
                provider_used: self.provider_id().into(),
                degraded_reason: None,
            })
        }
    }

    struct FailingLlm;

    #[async_trait]
    impl LlmSeam for FailingLlm {
        async fn generate_text(
            &self,
            _input: GenerateTextInput,
        ) -> Result<GenerateTextOutput, SeamError> {
            Err(SeamError::Llm("simulated provider crash".into()))
        }
    }

    #[tokio::test]
    async fn slow_slot_guard_releases_on_early_error_return() {
        let dir = tempdir().unwrap();
        let store = Arc::new(
            ScopedMemoryStore::open_in_memory(dir.path(), ScopeFirewall::default()).unwrap(),
        );
        let router = Arc::new(DecisionRouter::new(
            vec![Arc::new(AlwaysDelegateTaskDecision)],
            Duration::from_millis(200),
        ));
        let engine = SocialEngine::new(
            ScopeFirewall::default(),
            store,
            router,
            Arc::new(FailingLlm),
            "persona".into(),
        );
        let group = ActiveScope::group("qq", "9001").unwrap();
        let make_frame = |id: &str, ts: i64| EventFrame {
            frame_id: format!("f-{id}"),
            scope: group.clone(),
            platform: "qq".into(),
            channel_id: "9001".into(),
            started_at: ts,
            closed_at: ts,
            events: vec![InboundEvent {
                event_id: id.into(),
                seq: None,
                ts,
                platform: "qq".into(),
                scope: group.clone(),
                channel_id: "9001".into(),
                actor_id: "u1".into(),
                actor_name: "老王".into(),
                trust_tier: TrustTier::Member,
                kind: InboundEventKind::Message,
                text: Some("@martin 帮我查下这个问题".into()),
                reply_to_event_id: None,
                target_event_id: None,
                mentions_bot: true,
                attachments: vec![],
            }],
        };

        // First call fails inside SlowWorker -> OwnedSlowSlotGuard MUST release the scope lock!
        let err1 = engine
            .handle_frame(
                &make_frame("e1", 1_000),
                None,
                true,
                CancellationToken::new(),
            )
            .await;
        assert!(err1.is_err());

        // Verify scope slot is free by re-acquiring directly from slow_budget
        let mut bg = engine.slow_budget.lock().unwrap();
        assert!(
            bg.try_acquire(&group, "u2", TrustTier::Member, 2_000)
                .is_ok(),
            "OwnedSlowSlotGuard must release running_scopes on early ? error return!"
        );
    }

    struct VisionTriggerDecision;

    #[async_trait]
    impl DecisionSeam for VisionTriggerDecision {
        fn provider_id(&self) -> &str {
            "fake-vision-decision"
        }
        fn capabilities(&self) -> &DecisionCapabilities {
            static CAPS: DecisionCapabilities = DecisionCapabilities {
                supports_native_batch: true,
                max_batch_questions: 16,
                supports_vision: true,
                supports_structured_input: true,
                locality: Locality::InProcess,
            };
            &CAPS
        }
        async fn evaluate(
            &self,
            input: DecisionEvalInput,
        ) -> Result<DecisionEvalOutput, SeamError> {
            // Also verify lazy decay cleared stale somber tempo in trusted_meta!
            assert_eq!(input.context.trusted_meta["room_tempo"], "neutral(0)");
            let mut probs = HashMap::new();
            probs.insert("REPLY_FAST".into(), 0.92);
            probs.insert("IGNORE".into(), 0.08);
            let mut answers = HashMap::new();
            answers.insert(
                "gate_action".into(),
                DecisionAnswer::Choice {
                    status: AnswerStatus::Ok,
                    choice: "REPLY_FAST".into(),
                    raw_probabilities: probs.clone(),
                    calibrated_probabilities: probs,
                    entropy: 0.25,
                },
            );
            answers.insert(
                "inspect_vision".into(),
                DecisionAnswer::Predicate {
                    status: AnswerStatus::Ok,
                    raw_probability: 0.95,
                    calibrated_probability: 0.95,
                    unassigned_mass: None,
                },
            );
            Ok(DecisionEvalOutput {
                answers,
                latency_ms: 2,
                provider_used: self.provider_id().into(),
                degraded_reason: None,
            })
        }
    }

    struct VisionCapturingLlm {
        saw_vision: Arc<AtomicBool>,
    }

    #[async_trait]
    impl LlmSeam for VisionCapturingLlm {
        async fn generate_text(
            &self,
            input: GenerateTextInput,
        ) -> Result<GenerateTextOutput, SeamError> {
            assert!(!input.prompt.transient_tail.contains("somber"));
            if input.tier == LlmTier::Vision && !input.media.is_empty() {
                self.saw_vision.store(true, Ordering::SeqCst);
            }
            Ok(GenerateTextOutput {
                text: "图里是空指针报错，检查第12行。".into(),
                usage: TokenUsage {
                    input_tokens: 100,
                    cached_tokens: 75,
                    output_tokens: 15,
                },
            })
        }
    }

    #[tokio::test]
    async fn handle_frame_decays_stale_affect_on_read_and_routes_inspect_vision_to_vision_tier() {
        let dir = tempdir().unwrap();
        let store = Arc::new(
            ScopedMemoryStore::open_in_memory(dir.path(), ScopeFirewall::default()).unwrap(),
        );
        let group = ActiveScope::group("qq", "9002").unwrap();
        // Seed a 2-hour-old Somber(2) room tempo -> MUST decay to Neutral(0) on read!
        store
            .save_room_tempo(
                &group,
                &TempoState {
                    tag: RoomTempoTag::Somber,
                    level: AffectLevel::TWO,
                    updated_ts: 1_000,
                    updated_seq: 1,
                },
            )
            .unwrap();

        let saw_vision = Arc::new(AtomicBool::new(false));
        let engine = SocialEngine::new(
            ScopeFirewall::default(),
            store,
            Arc::new(DecisionRouter::new(
                vec![Arc::new(VisionTriggerDecision)],
                Duration::from_millis(500),
            )),
            Arc::new(VisionCapturingLlm {
                saw_vision: Arc::clone(&saw_vision),
            }),
            "persona".into(),
        );

        let frame = EventFrame {
            frame_id: "f-vis".into(),
            scope: group.clone(),
            platform: "qq".into(),
            channel_id: "9002".into(),
            started_at: 1_000 + 2 * 3_600_000,
            closed_at: 1_000 + 2 * 3_600_000,
            events: vec![InboundEvent {
                event_id: "e-vis".into(),
                seq: None,
                ts: 1_000 + 2 * 3_600_000,
                platform: "qq".into(),
                scope: group,
                channel_id: "9002".into(),
                actor_id: "u1".into(),
                actor_name: "老王".into(),
                trust_tier: TrustTier::Member,
                kind: InboundEventKind::Message,
                text: Some("@martin 看看这个截图".into()),
                reply_to_event_id: None,
                target_event_id: None,
                mentions_bot: true,
                attachments: vec![
                    AttachmentRef {
                        kind: AttachmentKind::Image,
                        local_path: None,
                        url: Some("data:image/png;base64,iVBORw0KGgo=".into()),
                        phash: Some("p1".into()),
                        mime_type: Some("image/png".into()),
                        caption: None,
                    },
                    // Unsafe local SSRF image URL must be filtered out before reaching Vision LLM!
                    AttachmentRef {
                        kind: AttachmentKind::Image,
                        local_path: None,
                        url: Some("http://127.0.0.1:3000/secret.png".into()),
                        phash: Some("p2".into()),
                        mime_type: Some("image/png".into()),
                        caption: None,
                    },
                ],
            }],
        };

        let out = engine
            .handle_frame(&frame, None, true, CancellationToken::new())
            .await
            .unwrap();
        assert!(
            saw_vision.load(Ordering::SeqCst),
            "inspect_vision must route to LlmTier::Vision with safe media"
        );
        assert_eq!(out.token_usage.as_ref().unwrap().cached_tokens, 75);
    }

    #[test]
    fn openai_usage_parses_cached_tokens_across_openai_and_deepseek_schemas() {
        let openai: ChatUsage = serde_json::from_str(
            r#"{"prompt_tokens":1000,"completion_tokens":50,"prompt_tokens_details":{"cached_tokens":768}}"#,
        )
        .unwrap();
        assert_eq!(openai.into_token_usage().cached_tokens, 768);

        let deepseek: ChatUsage = serde_json::from_str(
            r#"{"prompt_tokens":1000,"completion_tokens":50,"prompt_cache_hit_tokens":640}"#,
        )
        .unwrap();
        assert_eq!(deepseek.into_token_usage().cached_tokens, 640);
    }

    #[test]
    fn coarse_15m_timestamp_formats_utc_buckets_and_leap_days() {
        assert_eq!(coarse_15m_timestamp(0), "1970-01-01 00:00 UTC");
        assert_eq!(coarse_15m_timestamp(-500), "1969-12-31 23:45 UTC");
        assert_eq!(
            coarse_15m_timestamp(951_826_499_000),
            "2000-02-29 12:00 UTC"
        );
        assert_eq!(
            coarse_15m_timestamp(1_709_251_140_000),
            "2024-02-29 23:45 UTC"
        );
        assert_eq!(
            coarse_15m_timestamp(1_795_445_099_000),
            "2026-11-23 14:30 UTC"
        );
    }
}
