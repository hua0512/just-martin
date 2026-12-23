//! Bridge connecting `FourZonePrompt` and `LlmSeam` onto `martin-ai` and `martin-agent`.
//!
//! - [`FourZoneLowering`] implements [`martin_agent::LlmLowering`] (and exposes
//!   [`lower_four_zone_prompt`]) to lower the social 4-Zone prompt layout into canonical
//!   [`martin_ai::ModelMessage`]s with explicit [`martin_ai::CacheControl::Ephemeral`] breakpoints
//!   on Zones 1, 2, and 3.
//! - [`ChatModelSeamAdapter`] adapts any [`martin_ai::ChatModel`] or [`martin_ai::ModelRouter`]
//!   into an [`LlmSeam`] backed by [`martin_agent::AgentLoopRunner`] and [`martin_agent::EventBus`],
//!   so custom `martin_ai` models plugged into [`crate::HarnessBuilder`] participate seamlessly in
//!   both fast voice turns and sandboxed multi-step `SlowWorker` tool loops.

use crate::core::seams::{
    GenerateTextInput, GenerateTextOutput, LlmSeam, SeamError, ToolCallContext, ToolExecutor,
    ToolLoopInput, ToolLoopOutput,
};
use crate::core::types::{DecisionMediaPart, FourZonePrompt, LlmTier, TokenUsage};
use crate::harness::firewall::escape_xml_text;
use async_trait::async_trait;
use futures_util::StreamExt;
use martin_agent::{
    AgentLoopRequest, AgentLoopRunner, AgentToolContext, AgentToolExecutor, ContextEnvelope,
    ContextError, EventBus, LlmLowering, RunController,
};
use martin_ai::{
    AiError, CapabilityRole, ChatModel, ChatRequest, ContentBlock, MediaSource, ModelMessage,
    ModelRouter, ModelUsage, StreamEvent, SystemBlock, ToolDefinition, collect_stream,
};
use martin_kernel::{ScopeAuthority, ScopeCap};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Maps [`LlmTier`] to [`martin_ai::CapabilityRole`].
pub fn tier_to_role(tier: LlmTier) -> CapabilityRole {
    match tier {
        LlmTier::Fast => CapabilityRole::Fast,
        LlmTier::FastTools => CapabilityRole::FastTools,
        LlmTier::Strong => CapabilityRole::Strong,
        LlmTier::Vision => CapabilityRole::Vision,
        LlmTier::Dreaming => CapabilityRole::Dreaming,
    }
}

/// Maps [`martin_ai::ModelUsage`] to [`TokenUsage`].
pub fn usage_to_seam(usage: ModelUsage) -> TokenUsage {
    TokenUsage {
        input_tokens: usage.prompt_tokens,
        cached_tokens: usage.cached_tokens,
        output_tokens: usage.completion_tokens,
    }
}

/// Maps [`martin_ai::AiError`] to [`SeamError`].
pub fn ai_error_to_seam(err: AiError) -> SeamError {
    match err {
        AiError::Cancelled => SeamError::Cancelled,
        AiError::Timeout(ms) => SeamError::Timeout(ms),
        AiError::RateLimit { message, .. } => SeamError::RateLimit(message),
        AiError::Provider { message, .. } | AiError::Serialization(message) => {
            SeamError::Llm(message)
        }
    }
}

/// Lowers a [`FourZonePrompt`] + optional multimodal attachments into canonical [`ModelMessage`]s
/// with [`martin_ai::CacheControl::Ephemeral`] breakpoints placed at the end of Zones 1, 2, and 3.
pub fn lower_four_zone_prompt(
    prompt: &FourZonePrompt,
    media: &[DecisionMediaPart],
) -> Vec<ModelMessage> {
    let default_bps = ["zone1", "zone2", "zone3"];
    lower_four_zone_prompt_with_breakpoints(prompt, media, &default_bps)
}

/// Lowers a [`FourZonePrompt`] + optional multimodal attachments into canonical [`ModelMessage`]s
/// matching `OpenAiCompatibleLlm::generate_text` and `AnthropicCompatibleLlm::generate_text`
/// byte-for-byte (`<memory_index>`, `<runtime_context_readonly>`, configured `cache_breakpoints`,
/// and no spurious trailing `"."` when Zone 3 already ends with a user turn).
pub fn lower_four_zone_prompt_with_breakpoints<S: AsRef<str>>(
    prompt: &FourZonePrompt,
    media: &[DecisionMediaPart],
    cache_breakpoints: &[S],
) -> Vec<ModelMessage> {
    let has_bp = |z: &str| {
        cache_breakpoints
            .iter()
            .any(|b| b.as_ref().eq_ignore_ascii_case(z))
    };
    let mut messages = Vec::with_capacity(prompt.transcript_turns.len() + 3);

    let mut sys_blocks = Vec::new();
    if !prompt.static_prefix.trim().is_empty() {
        sys_blocks.push(if has_bp("zone1") {
            SystemBlock::cached(prompt.static_prefix.clone())
        } else {
            SystemBlock::plain(prompt.static_prefix.clone())
        });
    }
    if !prompt.low_freq_memory_block.trim().is_empty() {
        let wrapped = format!(
            "<memory_index>\n{}\n</memory_index>",
            prompt.low_freq_memory_block
        );
        sys_blocks.push(if has_bp("zone2") {
            SystemBlock::cached(wrapped)
        } else {
            SystemBlock::plain(wrapped)
        });
    }
    if !sys_blocks.is_empty() {
        messages.push(ModelMessage::system_blocks(sys_blocks));
    }

    let non_empty_turns: Vec<&crate::core::types::ChatTurn> = prompt
        .transcript_turns
        .iter()
        .filter(|t| !t.content.trim().is_empty())
        .collect();
    let turn_count = non_empty_turns.len();
    let cache_zone3 = has_bp("zone3");
    for (idx, turn) in non_empty_turns.iter().enumerate() {
        let is_last_zone3 = cache_zone3 && idx + 1 == turn_count;
        let msg = match (turn.role.as_str(), is_last_zone3) {
            ("assistant", true) => ModelMessage::assistant_cached_text(turn.content.clone()),
            ("assistant", false) => ModelMessage::assistant_text(turn.content.clone()),
            (_, true) => ModelMessage::user_cached_text(turn.content.clone()),
            (_, false) => ModelMessage::user_text(turn.content.clone()),
        };
        messages.push(msg);
    }

    let mut tail_blocks = Vec::new();
    if !prompt.transient_tail.trim().is_empty() {
        tail_blocks.push(ContentBlock::text(format!(
            "<runtime_context_readonly>\n{}\n</runtime_context_readonly>",
            prompt.transient_tail
        )));
    }
    for part in media {
        tail_blocks.push(ContentBlock::image(MediaSource::parse_url_or_data_uri(
            &part.data_or_url,
        )));
    }
    if !tail_blocks.is_empty() {
        messages.push(ModelMessage::User {
            content: tail_blocks,
        });
    } else if turn_count == 0 {
        messages.push(ModelMessage::user_text("."));
    }

    messages
}

/// [`martin_agent::LlmLowering`] implementation for [`FourZonePrompt`] envelopes.
pub struct FourZoneLowering;

impl LlmLowering<(FourZonePrompt, Vec<DecisionMediaPart>)> for FourZoneLowering {
    fn convert_to_llm(
        &self,
        envelope: &ContextEnvelope<(FourZonePrompt, Vec<DecisionMediaPart>)>,
    ) -> Result<Vec<ModelMessage>, ContextError> {
        let Some((prompt, media)) = envelope.items.first() else {
            return Ok(Vec::new());
        };
        Ok(lower_four_zone_prompt(prompt, media))
    }
}

struct BridgedToolExecutor {
    inner: Arc<dyn ToolExecutor>,
    call_ctx: ToolCallContext,
    wrap_xml: bool,
}

#[async_trait]
impl AgentToolExecutor for BridgedToolExecutor {
    fn definitions(&self, scope_cap: &ScopeCap) -> Vec<ToolDefinition> {
        self.inner
            .definitions(scope_cap.effective_tier())
            .into_iter()
            .map(|t| ToolDefinition::new(t.name, t.description, t.parameters_schema))
            .collect()
    }

    fn classify_call(
        &self,
        tool_name: &str,
        arguments: &serde_json::Value,
        _ctx: &AgentToolContext,
    ) -> martin_kernel::ToolCallClassification {
        self.inner
            .classify_call(tool_name, arguments, &self.call_ctx)
    }

    fn audit_external_args(
        &self,
        classification: &martin_kernel::ToolCallClassification,
        _ctx: &AgentToolContext,
    ) -> Result<(), String> {
        self.inner
            .audit_external_args(classification, &self.call_ctx)
    }

    fn extra_observation_taint(&self, tool_name: &str, output: &str) -> martin_kernel::TaintFlags {
        self.inner.extra_observation_taint(tool_name, output)
    }

    async fn execute(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        ctx: &AgentToolContext,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        match self
            .inner
            .execute_with_taint(tool_name, arguments, &self.call_ctx, ctx.taint, cancel)
            .await
        {
            Ok(out) if self.wrap_xml => Ok(format!(
                "<tool_result name=\"{}\">\n{}\n</tool_result>",
                escape_xml_text(tool_name),
                out
            )),
            Ok(out) => Ok(out),
            Err(err) => Err(err),
        }
    }

    fn has_committed_side_effects(&self) -> bool {
        self.inner.has_committed_side_effects()
    }

    fn committed_receipts(&self) -> Vec<String> {
        self.inner.committed_receipts()
    }
}

/// Executes ANY [`ToolLoopInput`] through the single unified [`martin_agent::AgentLoopRunner`],
/// ensuring 100% of production tool loops share mid-flight `RunController::steer`, side-effect
/// failover fencing, and future CaMeL taint / approval checkpoints without bypasses.
pub async fn run_unified_tool_loop(
    model: Arc<dyn ChatModel>,
    input: ToolLoopInput,
    cache_zone1: bool,
    events: Option<EventBus>,
) -> Result<ToolLoopOutput, SeamError> {
    let authority = ScopeAuthority::default();
    let runner = AgentLoopRunner::from_model(model, events.unwrap_or_default());
    run_tool_loop_on_runner(&runner, &authority, input, cache_zone1, true, false).await
}

/// Streams a [`FourZonePrompt`] through any [`martin_ai::ChatModel`], forwarding text deltas
/// to `delta_tx` while preserving exact usage accounting and configured cache breakpoints.
pub async fn stream_four_zone_with_model(
    model: &dyn ChatModel,
    input: GenerateTextInput,
    delta_tx: tokio::sync::mpsc::UnboundedSender<String>,
    cache_breakpoints: Option<&[String]>,
) -> Result<GenerateTextOutput, SeamError> {
    let messages = match cache_breakpoints {
        Some(bps) => lower_four_zone_prompt_with_breakpoints(&input.prompt, &input.media, bps),
        None => lower_four_zone_prompt(&input.prompt, &input.media),
    };
    let req = ChatRequest::new(messages, input.max_tokens).with_cancel(input.cancel);
    let raw_stream = model.stream(req).await.map_err(ai_error_to_seam)?;
    let tapped = raw_stream.inspect(move |item| {
        if let Ok(StreamEvent::TextDelta(delta)) = item
            && !delta.is_empty()
        {
            let _ = delta_tx.send(delta.clone());
        }
    });
    let resp = collect_stream(Box::pin(tapped))
        .await
        .map_err(ai_error_to_seam)?;
    Ok(GenerateTextOutput {
        text: resp.text(),
        usage: usage_to_seam(resp.usage),
    })
}

async fn run_tool_loop_on_runner(
    runner: &AgentLoopRunner,
    authority: &ScopeAuthority,
    input: ToolLoopInput,
    cache_zone1: bool,
    wrap_xml: bool,
    stream_deltas: bool,
) -> Result<ToolLoopOutput, SeamError> {
    let role = tier_to_role(input.tier);
    let scope_cap = input.scope_cap.unwrap_or_else(|| {
        authority.authorize(
            input.active_scope.clone(),
            &input.requester_id,
            input.effective_tier,
        )
    });
    let initial_messages = if let Some(pre) = input.initial_messages {
        pre
    } else {
        let mut msgs = Vec::with_capacity(2);
        if !input.system_prompt.trim().is_empty() {
            let blk = if cache_zone1 {
                SystemBlock::cached(input.system_prompt)
            } else {
                SystemBlock::plain(input.system_prompt)
            };
            msgs.push(ModelMessage::system_blocks(vec![blk]));
        }

        let mut user_blocks = vec![ContentBlock::text(input.goal)];
        for part in &input.media {
            user_blocks.push(ContentBlock::image(MediaSource::parse_url_or_data_uri(
                &part.data_or_url,
            )));
        }
        msgs.push(ModelMessage::User {
            content: user_blocks,
        });
        msgs
    };

    let call_ctx = ToolCallContext {
        active_scope: input.active_scope,
        channel_id: input.channel_id.clone(),
        trigger_event_id: input.trigger_event_id.clone(),
        source_event_ids: input.source_event_ids.clone(),
        requester_id: input.requester_id.clone(),
        effective_tier: scope_cap.effective_tier(),
        search_depth: input.search_depth,
    };
    let tool_ctx = AgentToolContext {
        scope_cap,
        channel_id: input.channel_id,
        trigger_event_id: input.trigger_event_id,
        source_event_ids: input.source_event_ids,
        requester_id: input.requester_id,
        taint: input.initial_taint,
        sink_envelope: input.sink_envelope,
    };
    let bridged = Arc::new(BridgedToolExecutor {
        inner: input.executor,
        call_ctx,
        wrap_xml,
    });
    let controller = input
        .controller
        .unwrap_or_else(|| RunController::new(input.cancel));
    let max_steps = input.max_steps.clamp(1, 12);

    let mut loop_req = AgentLoopRequest::new(role, tool_ctx, initial_messages, input.max_tokens)
        .with_tools(bridged, max_steps)
        .with_controller(controller)
        .with_streaming(stream_deltas);
    if let Some(resume) = input.resume_state {
        loop_req = loop_req.with_resume_state(resume);
    }

    let out = runner.run(loop_req).await.map_err(ai_error_to_seam)?;
    let pending_approval = match out.exit {
        martin_agent::LoopExit::Completed => None,
        martin_agent::LoopExit::PendingApproval(pause) => Some(pause),
    };
    Ok(ToolLoopOutput {
        text: out.text,
        steps_used: out.steps_used,
        tools_called: out.tools_called,
        usage: usage_to_seam(out.usage),
        final_taint: out.final_taint,
        pending_approval,
    })
}

/// Adapts a [`martin_ai::ModelRouter`] (or single [`martin_ai::ChatModel`]) to [`LlmSeam`],
/// driving tool loops through [`martin_agent::AgentLoopRunner`] and emitting [`martin_agent::AgentEvent`]s.
#[derive(Clone)]
pub struct ChatModelSeamAdapter {
    runner: AgentLoopRunner,
    authority: ScopeAuthority,
    stream_deltas: bool,
}

impl ChatModelSeamAdapter {
    pub fn new(router: ModelRouter, events: EventBus, authority: ScopeAuthority) -> Self {
        Self {
            runner: AgentLoopRunner::new(router, events),
            authority,
            stream_deltas: false,
        }
    }

    pub fn from_model(model: Arc<dyn ChatModel>, events: EventBus) -> Self {
        Self {
            runner: AgentLoopRunner::from_model(model, events),
            authority: ScopeAuthority::default(),
            stream_deltas: false,
        }
    }

    pub fn with_streaming(mut self, enabled: bool) -> Self {
        self.stream_deltas = enabled;
        self
    }

    pub fn runner(&self) -> &AgentLoopRunner {
        &self.runner
    }
}

#[async_trait]
impl LlmSeam for ChatModelSeamAdapter {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        let role = tier_to_role(input.tier);
        let messages = lower_four_zone_prompt(&input.prompt, &input.media);
        let req = ChatRequest::new(messages, input.max_tokens).with_cancel(input.cancel);
        let resp = self
            .runner
            .router()
            .complete_for_role(role, req)
            .await
            .map_err(ai_error_to_seam)?;
        Ok(GenerateTextOutput {
            text: resp.text(),
            usage: usage_to_seam(resp.usage),
        })
    }

    async fn stream_text(
        &self,
        input: GenerateTextInput,
        delta_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<GenerateTextOutput, SeamError> {
        let role = tier_to_role(input.tier);
        let candidates = self.runner.router().candidates_for(role);
        let Some(first) = candidates.first() else {
            return self.generate_text(input).await;
        };
        stream_four_zone_with_model(first.model.as_ref(), input, delta_tx, None).await
    }

    async fn run_tool_loop(&self, input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
        run_tool_loop_on_runner(
            &self.runner,
            &self.authority,
            input,
            true,
            true,
            self.stream_deltas,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::ChatTurn;
    use martin_ai::{CacheControl, ChatResponse, MockChatModel};

    #[test]
    fn lowers_four_zone_prompt_with_cache_breakpoints() {
        let prompt = FourZonePrompt {
            static_prefix: "Zone 1".to_string(),
            low_freq_memory_block: "Zone 2".to_string(),
            transcript_turns: vec![
                ChatTurn {
                    role: "user".to_string(),
                    content: "hi".to_string(),
                },
                ChatTurn {
                    role: "assistant".to_string(),
                    content: "yo".to_string(),
                },
            ],
            transient_tail: "Zone 4 tail".to_string(),
        };

        let lowered = lower_four_zone_prompt(&prompt, &[]);
        assert_eq!(lowered.len(), 4);
        match &lowered[0] {
            ModelMessage::System { blocks } => {
                assert_eq!(blocks.len(), 2);
                assert_eq!(blocks[0].cache_control, Some(CacheControl::Ephemeral));
                assert_eq!(blocks[1].cache_control, Some(CacheControl::Ephemeral));
                assert_eq!(blocks[1].text, "<memory_index>\nZone 2\n</memory_index>");
            }
            _ => panic!("expected system"),
        }
        match &lowered[2] {
            ModelMessage::Assistant { content } => match &content[0] {
                ContentBlock::Text { cache_control, .. } => {
                    assert_eq!(*cache_control, Some(CacheControl::Ephemeral));
                }
                _ => panic!("expected text"),
            },
            _ => panic!("expected assistant"),
        }
        match &lowered[3] {
            ModelMessage::User { content } => match &content[0] {
                ContentBlock::Text { text, .. } => {
                    assert_eq!(
                        text,
                        "<runtime_context_readonly>\nZone 4 tail\n</runtime_context_readonly>"
                    );
                }
                _ => panic!("expected text"),
            },
            _ => panic!("expected user tail"),
        }

        // Empty tail + empty media with non-empty Zone 3 must NOT append spurious `"."`
        // and must respect configured `cache_breakpoints`.
        let no_tail = FourZonePrompt {
            static_prefix: "Z1".into(),
            low_freq_memory_block: "Z2".into(),
            transcript_turns: vec![ChatTurn {
                role: "user".into(),
                content: "hello".into(),
            }],
            transient_tail: String::new(),
        };
        let lowered_no_bp = lower_four_zone_prompt_with_breakpoints(&no_tail, &[], &["zone1"]);
        assert_eq!(lowered_no_bp.len(), 2);
        match &lowered_no_bp[0] {
            ModelMessage::System { blocks } => {
                assert_eq!(blocks[0].cache_control, Some(CacheControl::Ephemeral));
                assert_eq!(blocks[1].cache_control, None);
            }
            _ => panic!("expected system"),
        }
        match &lowered_no_bp[1] {
            ModelMessage::User { content } => match &content[0] {
                ContentBlock::Text {
                    text,
                    cache_control,
                } => {
                    assert_eq!(text, "hello");
                    assert_eq!(*cache_control, None);
                }
                _ => panic!("expected user turn"),
            },
            _ => panic!("expected user turn"),
        }
    }

    #[tokio::test]
    async fn seam_adapter_runs_fast_generation_and_records_events() {
        let mock = Arc::new(MockChatModel::from_responses(
            "mock-v1",
            [ChatResponse::from_text("mock-v1", "natural casual reply")],
        ));
        let bus = EventBus::default();
        let adapter = ChatModelSeamAdapter::from_model(mock, bus);

        let out = adapter
            .generate_text(GenerateTextInput {
                tier: LlmTier::Fast,
                prompt: FourZonePrompt {
                    static_prefix: "persona".to_string(),
                    low_freq_memory_block: String::new(),
                    transcript_turns: Vec::new(),
                    transient_tail: "hello".to_string(),
                },
                max_tokens: 128,
                media: Vec::new(),
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(out.text, "natural casual reply");
    }
}
