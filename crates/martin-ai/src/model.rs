//! Pure single-turn `ChatModel` trait and deterministic `MockChatModel`.
//!
//! Following the `pi-ai` design principle, `ChatModel` performs **single-turn** model invocation
//! (`complete` and `stream`) with zero embedded ReAct loop or domain prompt coupling.

use crate::message::{ContentBlock, ModelMessage, ModelUsage, StopReason, ToolDefinition};
use crate::stream::{ModelStream, collect_stream, response_to_stream};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

/// Unified error returned by [`ChatModel`] implementations.
#[derive(Debug, Clone, Error)]
pub enum AiError {
    #[error("rate limited by `{provider}`: {message}")]
    RateLimit { provider: String, message: String },
    #[error("provider `{provider}` error (status {status:?}): {message}")]
    Provider {
        provider: String,
        status: Option<u16>,
        message: String,
    },
    #[error("model request timed out after {0}ms")]
    Timeout(u64),
    #[error("model request cancelled")]
    Cancelled,
    #[error("serialization error: {0}")]
    Serialization(String),
}

impl AiError {
    /// Returns `true` if failing over to a backup model in [`crate::ModelRouter`] is safe.
    pub fn is_retriable(&self) -> bool {
        match self {
            Self::Cancelled | Self::Serialization(_) => false,
            Self::RateLimit { .. } | Self::Timeout(_) => true,
            Self::Provider { status, .. } => {
                // Retry on transport errors (`None`), 408, 429, and 5xx; also allow fallback across
                // heterogeneous providers when an upstream relay returns 4xx model/auth issues.
                !matches!(status, Some(400 | 422))
            }
        }
    }
}

/// Tool selection policy passed alongside `ChatRequest::tools`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    #[default]
    Auto,
    /// Keeps `tools` declared on the wire (required by Anthropic and strict OpenAI/vLLM servers
    /// whenever prior messages contain tool calls/results) while forcing pure text synthesis.
    None,
}

/// Provider-neutral single-turn model invocation payload.
#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub messages: Vec<ModelMessage>,
    pub tools: Vec<ToolDefinition>,
    pub tool_choice: ToolChoice,
    pub max_tokens: u32,
    pub temperature: Option<f64>,
    pub cancel: CancellationToken,
}

impl ChatRequest {
    pub fn new(messages: Vec<ModelMessage>, max_tokens: u32) -> Self {
        Self {
            messages,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            max_tokens,
            temperature: None,
            cancel: CancellationToken::new(),
        }
    }

    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    pub fn with_tool_choice(mut self, tool_choice: ToolChoice) -> Self {
        self.tool_choice = tool_choice;
        self
    }

    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = Some(temperature);
        self
    }

    pub fn with_cancel(mut self, cancel: CancellationToken) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Completed single-turn model output.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatResponse {
    pub content: Vec<ContentBlock>,
    pub stop_reason: StopReason,
    pub usage: ModelUsage,
    pub model: String,
}

impl ChatResponse {
    pub fn from_text(model: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            content: vec![ContentBlock::text(text)],
            stop_reason: StopReason::EndTurn,
            usage: ModelUsage::default(),
            model: model.into(),
        }
    }

    /// Concatenates all `ContentBlock::Text` segments in order.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for block in &self.content {
            if let ContentBlock::Text { text, .. } = block {
                out.push_str(text);
            }
        }
        out
    }

    /// Concatenates any `ContentBlock::Thinking` segments.
    pub fn thinking(&self) -> Option<String> {
        let mut out = String::new();
        for block in &self.content {
            if let ContentBlock::Thinking { thinking, .. } = block {
                out.push_str(thinking);
            }
        }
        if out.is_empty() { None } else { Some(out) }
    }

    /// Extracts all tool calls requested in this turn as `(id, name, arguments)`.
    pub fn tool_calls(&self) -> Vec<(&str, &str, &serde_json::Value)> {
        self.content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolCall {
                    id,
                    name,
                    arguments,
                } => Some((id.as_str(), name.as_str(), arguments)),
                _ => None,
            })
            .collect()
    }
}

/// Single-turn model provider interface (`OpenAiChatModel`, `AnthropicChatModel`, `MockChatModel`).
#[async_trait]
pub trait ChatModel: Send + Sync {
    fn provider_id(&self) -> &str;
    fn model_id(&self) -> &str;

    /// Executes a single model turn and returns the assembled [`ChatResponse`].
    async fn complete(&self, req: ChatRequest) -> Result<ChatResponse, AiError> {
        let stream = self.stream(req).await?;
        collect_stream(stream).await
    }

    /// Streams incremental [`crate::StreamEvent`] deltas for a single model turn.
    async fn stream(&self, req: ChatRequest) -> Result<ModelStream, AiError>;
}

type MockResponder = Arc<dyn Fn(&ChatRequest) -> Result<ChatResponse, AiError> + Send + Sync>;

/// Deterministic scriptable [`ChatModel`] for unit tests, doc-tests, and offline evaluations.
#[derive(Clone)]
pub struct MockChatModel {
    provider: String,
    model: String,
    queue: Arc<Mutex<VecDeque<Result<ChatResponse, AiError>>>>,
    fallback: Option<MockResponder>,
    recorded: Arc<Mutex<Vec<ChatRequest>>>,
}

impl MockChatModel {
    pub fn from_responses(
        model: impl Into<String>,
        responses: impl IntoIterator<Item = ChatResponse>,
    ) -> Self {
        Self {
            provider: "mock".to_string(),
            model: model.into(),
            queue: Arc::new(Mutex::new(responses.into_iter().map(Ok).collect())),
            fallback: None,
            recorded: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn from_fn<F>(model: impl Into<String>, responder: F) -> Self
    where
        F: Fn(&ChatRequest) -> Result<ChatResponse, AiError> + Send + Sync + 'static,
    {
        Self {
            provider: "mock".to_string(),
            model: model.into(),
            queue: Arc::new(Mutex::new(VecDeque::new())),
            fallback: Some(Arc::new(responder)),
            recorded: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn recorded_requests(&self) -> Vec<ChatRequest> {
        self.recorded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

#[async_trait]
impl ChatModel for MockChatModel {
    fn provider_id(&self) -> &str {
        &self.provider
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    async fn complete(&self, req: ChatRequest) -> Result<ChatResponse, AiError> {
        if req.cancel.is_cancelled() {
            return Err(AiError::Cancelled);
        }
        self.recorded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(req.clone());

        let next = self
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front();
        if let Some(res) = next {
            return res;
        }
        if let Some(ref fb) = self.fallback {
            return fb(&req);
        }
        Ok(ChatResponse::from_text(self.model.clone(), ""))
    }

    async fn stream(&self, req: ChatRequest) -> Result<ModelStream, AiError> {
        let resp = self.complete(req).await?;
        Ok(response_to_stream(resp))
    }
}
