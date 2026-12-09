//! Universal single-turn & multi-step tool loop (`AgentLoopRunner`).
//!
//! Written **once** over [`martin_ai::ChatModel`] / [`martin_ai::ModelRouter`], eliminating
//! per-provider tool-loop duplication while enforcing:
//! - Capability-gated tool execution ([`martin_kernel::ScopeCap`]);
//! - Pessimistic side-effect failover fencing (never replaying from step 0 on a backup model once
//!   a mutating tool has committed);
//! - Mid-run [`RunController::take_steering`] interrupts (emitting synthetic skipped `ToolResult`
//!   blocks so OpenAI/Anthropic `tool_call_id` pairing stays valid) and `follow_up` continuations;
//! - Fine-grained [`AgentEvent`] lifecycle emission (including live streaming deltas).

use crate::control::RunController;
use crate::event::{AgentEvent, EventBus};
use async_trait::async_trait;
use futures_util::StreamExt;
use martin_ai::{
    AiError, CapabilityRole, ChatModel, ChatRequest, ChatResponse, ModelMessage,
    ModelRouter, ModelUsage, StreamEvent, ToolChoice, ToolDefinition, collect_stream,
};
use martin_kernel::ScopeCap;
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// Provenance and System 0 capability context passed to every tool execution.
#[derive(Debug, Clone)]
pub struct AgentToolContext {
    pub scope_cap: ScopeCap,
    pub channel_id: String,
    pub trigger_event_id: String,
    pub source_event_ids: Vec<String>,
    pub requester_id: String,
}

/// System-0-sandboxed tool executor invoked by [`AgentLoopRunner`].
#[async_trait]
pub trait AgentToolExecutor: Send + Sync {
    fn definitions(&self, scope_cap: &ScopeCap) -> Vec<ToolDefinition>;

    async fn execute(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        ctx: &AgentToolContext,
        cancel: CancellationToken,
    ) -> Result<String, String>;

    /// Returns `true` once any mutating tool has committed or been pessimistically dispatched.
    fn has_committed_side_effects(&self) -> bool {
        false
    }

    /// Human-readable receipts of committed side effects so callers never ghost the user if a
    /// subsequent synthesis step fails.
    fn committed_receipts(&self) -> Vec<String> {
        Vec::new()
    }
}

/// Request parameters for [`AgentLoopRunner`].
#[derive(Clone)]
pub struct AgentLoopRequest {
    pub run_id: String,
    pub role: CapabilityRole,
    pub tool_ctx: AgentToolContext,
    pub initial_messages: Vec<ModelMessage>,
    pub max_steps: usize,
    pub max_tokens: u32,
    pub temperature: Option<f64>,
    pub stream_deltas: bool,
    pub executor: Option<Arc<dyn AgentToolExecutor>>,
    pub controller: RunController,
}

impl AgentLoopRequest {
    pub fn new(
        role: CapabilityRole,
        tool_ctx: AgentToolContext,
        initial_messages: Vec<ModelMessage>,
        max_tokens: u32,
    ) -> Self {
        Self {
            run_id: Uuid::new_v4().to_string(),
            role,
            tool_ctx,
            initial_messages,
            max_steps: 1,
            max_tokens,
            temperature: None,
            stream_deltas: false,
            executor: None,
            controller: RunController::default(),
        }
    }

    pub fn with_tools(mut self, executor: Arc<dyn AgentToolExecutor>, max_steps: usize) -> Self {
        self.executor = Some(executor);
        self.max_steps = max_steps.max(1);
        self
    }

    pub fn with_controller(mut self, controller: RunController) -> Self {
        self.controller = controller;
        self
    }

    pub fn with_streaming(mut self, enabled: bool) -> Self {
        self.stream_deltas = enabled;
        self
    }
}

/// Output produced by a completed [`AgentLoopRunner`] run.
#[derive(Debug, Clone)]
pub struct AgentLoopOutput {
    pub run_id: String,
    pub text: String,
    pub messages: Vec<ModelMessage>,
    pub steps_used: usize,
    pub tools_called: Vec<String>,
    pub usage: ModelUsage,
}

/// Universal agent execution loop running over [`ModelRouter`] and [`EventBus`].
#[derive(Clone)]
pub struct AgentLoopRunner {
    router: ModelRouter,
    events: EventBus,
}

impl AgentLoopRunner {
    pub fn new(router: ModelRouter, events: EventBus) -> Self {
        Self { router, events }
    }

    pub fn from_model(model: Arc<dyn ChatModel>, events: EventBus) -> Self {
        Self {
            router: ModelRouter::uniform("default", model),
            events,
        }
    }

    pub fn event_bus(&self) -> &EventBus {
        &self.events
    }

    pub fn router(&self) -> &ModelRouter {
        &self.router
    }

    /// Executes the agent loop across model candidates with side-effect-safe failover.
    pub async fn run(&self, req: AgentLoopRequest) -> Result<AgentLoopOutput, AiError> {
        let candidates = self.router.candidates_for(req.role);
        if candidates.is_empty() {
            return Err(AiError::Provider {
                provider: "router".to_string(),
                status: None,
                message: format!("no model configured for role `{}`", req.role.as_str()),
            });
        }

        let scope = req.tool_ctx.scope_cap.scope().clone();
        self.events.emit(AgentEvent::RunStart {
            run_id: req.run_id.clone(),
            scope: scope.clone(),
        });

        let mut last_err = None;
        for entry in candidates {
            let max_tokens = match entry.max_output_tokens {
                Some(cap) => req.max_tokens.min(cap),
                None => req.max_tokens,
            };
            let max_steps = match entry.max_tool_steps {
                Some(cap) => req.max_steps.min(cap).max(1),
                None => req.max_steps.max(1),
            };

            match self
                .run_with_single_model(entry.model.as_ref(), &req, max_tokens, max_steps)
                .await
            {
                Ok(out) => {
                    self.events.emit(AgentEvent::RunEnd {
                        run_id: req.run_id,
                        scope,
                        steps: out.steps_used,
                        usage: out.usage,
                        cancelled: false,
                    });
                    return Ok(out);
                }
                Err(AiError::Cancelled) => {
                    self.events.emit(AgentEvent::RunEnd {
                        run_id: req.run_id,
                        scope,
                        steps: 0,
                        usage: ModelUsage::default(),
                        cancelled: true,
                    });
                    return Err(AiError::Cancelled);
                }
                Err(err) => {
                    let committed = req
                        .executor
                        .as_ref()
                        .is_some_and(|ex| ex.has_committed_side_effects());
                    if committed || !err.is_retriable() {
                        if committed {
                            tracing::warn!(
                                run_id = %req.run_id,
                                profile = %entry.profile_id,
                                error = %err,
                                "refusing tool-loop failover after committed side effects"
                            );
                        }
                        self.events.emit(AgentEvent::RunEnd {
                            run_id: req.run_id,
                            scope,
                            steps: 0,
                            usage: ModelUsage::default(),
                            cancelled: false,
                        });
                        return Err(err);
                    }
                    tracing::warn!(
                        run_id = %req.run_id,
                        profile = %entry.profile_id,
                        error = %err,
                        "agent loop failed prior to side effects; failing over to next candidate"
                    );
                    last_err = Some(err);
                }
            }
        }

        self.events.emit(AgentEvent::RunEnd {
            run_id: req.run_id,
            scope,
            steps: 0,
            usage: ModelUsage::default(),
            cancelled: false,
        });
        Err(last_err.unwrap())
    }

    async fn run_with_single_model(
        &self,
        model: &dyn ChatModel,
        req: &AgentLoopRequest,
        max_tokens: u32,
        max_steps: usize,
    ) -> Result<AgentLoopOutput, AiError> {
        let cancel = req.controller.cancellation_token();
        let tool_defs = match &req.executor {
            Some(ex) => ex.definitions(&req.tool_ctx.scope_cap),
            None => Vec::new(),
        };

        let mut messages = req.initial_messages.clone();
        let approx_chars: usize = messages
            .iter()
            .map(|m| serde_json::to_string(m).map(|s| s.len()).unwrap_or(0))
            .sum();
        self.events.emit(AgentEvent::ContextBuilt {
            run_id: req.run_id.clone(),
            message_count: messages.len(),
            approx_chars,
        });

        let mut total_usage = ModelUsage::default();
        let mut tools_called = Vec::new();
        let mut steps_used = 0usize;
        let mut last_text = String::new();
        let effective_max_steps = max_steps.max(1);

        while steps_used < effective_max_steps {
            if cancel.is_cancelled() {
                return Err(AiError::Cancelled);
            }
            steps_used += 1;
            let is_final_step = steps_used == effective_max_steps;
            self.events.emit(AgentEvent::TurnStart {
                run_id: req.run_id.clone(),
                step: steps_used,
                role: req.role,
                model: model.model_id().to_string(),
            });

            // Keep `tools` declared on the final synthesis step whenever prior turns invoked tools
            // (required by Anthropic and strict OpenAI/vLLM servers), disabling further tool calls
            // via `ToolChoice::None`.
            let (step_tools, step_tool_choice) = if tool_defs.is_empty() {
                (Vec::new(), ToolChoice::Auto)
            } else if !is_final_step {
                (tool_defs.clone(), ToolChoice::Auto)
            } else if !tools_called.is_empty() {
                (tool_defs.clone(), ToolChoice::None)
            } else {
                (Vec::new(), ToolChoice::Auto)
            };

            let chat_req = ChatRequest {
                messages: messages.clone(),
                tools: step_tools,
                tool_choice: step_tool_choice,
                max_tokens,
                temperature: req.temperature,
                cancel: cancel.clone(),
            };

            let resp = self
                .invoke_model_turn(model, chat_req, &req.run_id, steps_used, req.stream_deltas)
                .await?;
            total_usage.accumulate(resp.usage);
            self.events.emit(AgentEvent::TurnEnd {
                run_id: req.run_id.clone(),
                step: steps_used,
                usage: resp.usage,
            });

            let step_text = resp.text();
            if !step_text.trim().is_empty() {
                last_text = step_text;
            }

            let requested_tools: Vec<(String, String, serde_json::Value)> = resp
                .tool_calls()
                .into_iter()
                .map(|(id, name, args)| (id.to_string(), name.to_string(), args.clone()))
                .collect();

            messages.push(ModelMessage::Assistant {
                content: resp.content.clone(),
            });

            if is_final_step || requested_tools.is_empty() || req.executor.is_none() {
                // Before exiting, check if any `follow_up` messages arrived during generation!
                let follow_ups = req.controller.take_follow_ups();
                if !is_final_step && !follow_ups.is_empty() {
                    self.events.emit(AgentEvent::FollowUpQueued {
                        run_id: req.run_id.clone(),
                        count: follow_ups.len(),
                    });
                    messages.extend(follow_ups);
                    continue;
                }

                return Ok(AgentLoopOutput {
                    run_id: req.run_id.clone(),
                    text: last_text,
                    messages,
                    steps_used,
                    tools_called,
                    usage: total_usage,
                });
            }

            let executor = req.executor.as_ref().unwrap();
            let total_in_batch = requested_tools.len();
            let mut steered_msgs: Vec<ModelMessage> = Vec::new();

            for (idx, (call_id, tool_name, arguments)) in requested_tools.into_iter().enumerate() {
                if cancel.is_cancelled() {
                    return Err(AiError::Cancelled);
                }

                if !steered_msgs.is_empty() {
                    // Preserve strict OpenAI/Anthropic `tool_call_id` pairing for skipped tools!
                    messages.push(ModelMessage::tool_result(
                        call_id,
                        tool_name,
                        "[tool skipped due to mid-run user steering]",
                        true,
                    ));
                    continue;
                }

                self.events.emit(AgentEvent::ToolExecutionStart {
                    run_id: req.run_id.clone(),
                    step: steps_used,
                    call_id: call_id.clone(),
                    tool_name: tool_name.clone(),
                });
                tools_called.push(tool_name.clone());

                let started = Instant::now();
                let exec_res = if !arguments.is_object() {
                    let msg = arguments
                        .as_str()
                        .unwrap_or("malformed tool arguments (expected JSON object)")
                        .to_string();
                    Err(msg)
                } else {
                    executor
                        .execute(&tool_name, arguments, &req.tool_ctx, cancel.clone())
                        .await
                };
                let duration_ms = started.elapsed().as_millis() as u64;

                let (content, is_error) = match exec_res {
                    Ok(out) => (out, false),
                    Err(err) => (format!("tool_error: {err}"), true),
                };

                self.events.emit(AgentEvent::ToolExecutionEnd {
                    run_id: req.run_id.clone(),
                    step: steps_used,
                    call_id: call_id.clone(),
                    tool_name: tool_name.clone(),
                    is_error,
                    duration_ms,
                });

                messages.push(ModelMessage::tool_result(
                    call_id, tool_name, content, is_error,
                ));

                // Poll mid-run `steer()` after each completed tool execution!
                let newly_steered = req.controller.take_steering();
                if !newly_steered.is_empty() {
                    let skipped = total_in_batch.saturating_sub(idx + 1);
                    self.events.emit(AgentEvent::Steered {
                        run_id: req.run_id.clone(),
                        skipped_tools: skipped,
                    });
                    steered_msgs.extend(newly_steered);
                }
            }

            if !steered_msgs.is_empty() {
                messages.extend(steered_msgs);
            }
        }

        Ok(AgentLoopOutput {
            run_id: req.run_id.clone(),
            text: last_text,
            messages,
            steps_used,
            tools_called,
            usage: total_usage,
        })
    }

    async fn invoke_model_turn(
        &self,
        model: &dyn ChatModel,
        chat_req: ChatRequest,
        run_id: &str,
        step: usize,
        stream_deltas: bool,
    ) -> Result<ChatResponse, AiError> {
        if !stream_deltas {
            return model.complete(chat_req).await;
        }

        let raw_stream = model.stream(chat_req).await?;
        let bus = self.events.clone();
        let run_id_owned = run_id.to_string();
        let tapped = raw_stream.inspect(move |item| {
            if let Ok(ev) = item {
                match ev {
                    StreamEvent::TextDelta(d) => bus.emit(AgentEvent::MessageDelta {
                        run_id: run_id_owned.clone(),
                        step,
                        delta: d.clone(),
                    }),
                    StreamEvent::ThinkingDelta(d) => bus.emit(AgentEvent::ThinkingDelta {
                        run_id: run_id_owned.clone(),
                        step,
                        delta: d.clone(),
                    }),
                    _ => {}
                }
            }
        });
        collect_stream(Box::pin(tapped)).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use martin_ai::ContentBlock;
    use martin_ai::MockChatModel;
    use martin_kernel::{ActiveScope, ScopeAuthority, TrustTier};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct TestTools {
        handle_for_steer: Option<crate::RunHandle>,
        mutated: AtomicBool,
    }

    #[async_trait]
    impl AgentToolExecutor for TestTools {
        fn definitions(&self, _scope_cap: &ScopeCap) -> Vec<ToolDefinition> {
            vec![ToolDefinition::new(
                "lookup",
                "test lookup",
                serde_json::json!({"type": "object"}),
            )]
        }

        async fn execute(
            &self,
            tool_name: &str,
            _arguments: serde_json::Value,
            _ctx: &AgentToolContext,
            _cancel: CancellationToken,
        ) -> Result<String, String> {
            if tool_name == "mutate" {
                self.mutated.store(true, Ordering::SeqCst);
            }
            if let Some(ref h) = self.handle_for_steer {
                h.steer(ModelMessage::user_text("actually switch topic!"));
            }
            Ok("result_ok".to_string())
        }

        fn has_committed_side_effects(&self) -> bool {
            self.mutated.load(Ordering::SeqCst)
        }
    }

    fn sample_tool_ctx() -> AgentToolContext {
        let auth = ScopeAuthority::default();
        let scope = ActiveScope::private("telegram", "u1").unwrap();
        AgentToolContext {
            scope_cap: auth.authorize(scope, "u1", TrustTier::Member),
            channel_id: "u1".to_string(),
            trigger_event_id: "ev1".to_string(),
            source_event_ids: vec!["ev1".to_string()],
            requester_id: "u1".to_string(),
        }
    }

    #[tokio::test]
    async fn steer_skips_remaining_tools_with_valid_pairing_and_emits_events() {
        let first_turn = ChatResponse {
            content: vec![
                ContentBlock::tool_call("c1", "lookup", serde_json::json!({})),
                ContentBlock::tool_call("c2", "lookup", serde_json::json!({})),
            ],
            stop_reason: martin_ai::StopReason::ToolUse,
            usage: ModelUsage::default(),
            model: "mock".to_string(),
        };
        let second_turn = ChatResponse::from_text("mock", "Steered reply!");
        let model = Arc::new(MockChatModel::from_responses(
            "mock",
            [first_turn, second_turn],
        ));

        let bus = EventBus::default();
        let recorder = bus.record();
        let runner = AgentLoopRunner::from_model(model.clone(), bus);

        let controller = RunController::default();
        let handle = controller.handle();
        let tools = Arc::new(TestTools {
            handle_for_steer: Some(handle),
            mutated: AtomicBool::new(false),
        });

        let req = AgentLoopRequest::new(
            CapabilityRole::FastTools,
            sample_tool_ctx(),
            vec![ModelMessage::user_text("run two lookups")],
            128,
        )
        .with_tools(tools, 4)
        .with_controller(controller)
        .with_streaming(true);

        let out = runner.run(req).await.unwrap();
        assert_eq!(out.text, "Steered reply!");
        assert_eq!(out.tools_called, vec!["lookup"]); // c2 was skipped!

        // Verify c2 still received a synthetic `ToolResult` before the steering user message!
        let second_req = &model.recorded_requests()[1];
        assert!(second_req.messages.iter().any(|m| matches!(
            m,
            ModelMessage::ToolResult {
                tool_call_id,
                is_error: true,
                ..
            } if tool_call_id == "c2"
        )));

        let events = recorder.snapshot();
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::Steered {
                skipped_tools: 1,
                ..
            }
        )));
    }

    #[tokio::test]
    async fn side_effect_fence_blocks_replay_on_fallback_provider() {
        let primary = Arc::new(MockChatModel::from_fn("primary", |req| {
            // First step triggers `mutate`, second step fails with 429!
            let has_tool_result = req
                .messages
                .iter()
                .any(|m| matches!(m, ModelMessage::ToolResult { .. }));
            if !has_tool_result {
                Ok(ChatResponse {
                    content: vec![ContentBlock::tool_call(
                        "m1",
                        "mutate",
                        serde_json::json!({}),
                    )],
                    stop_reason: martin_ai::StopReason::ToolUse,
                    usage: ModelUsage::default(),
                    model: "primary".to_string(),
                })
            } else {
                Err(AiError::RateLimit {
                    provider: "primary".to_string(),
                    message: "429 after side effect".to_string(),
                })
            }
        }));
        let backup = Arc::new(MockChatModel::from_responses(
            "backup",
            [ChatResponse::from_text("backup", "should NOT run")],
        ));

        let router = ModelRouter::default().with_role(
            CapabilityRole::Strong,
            [
                martin_ai::ModelRouteEntry::new("p1", primary),
                martin_ai::ModelRouteEntry::new("p2", backup.clone()),
            ],
        );
        let runner = AgentLoopRunner::new(router, EventBus::default());
        let tools = Arc::new(TestTools {
            handle_for_steer: None,
            mutated: AtomicBool::new(false),
        });

        let req = AgentLoopRequest::new(
            CapabilityRole::Strong,
            sample_tool_ctx(),
            vec![ModelMessage::user_text("schedule something")],
            128,
        )
        .with_tools(tools, 4);

        let res = runner.run(req).await;
        assert!(res.is_err());
        assert!(backup.recorded_requests().is_empty());
    }
}
