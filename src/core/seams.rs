use crate::core::types::{
    ActiveScope, DecisionAnswer, DecisionCapabilities, DecisionContext, DecisionMediaPart,
    DecisionQuestion, FourZonePrompt, InboundEvent, LlmTier, OutboundAction, TokenUsage, TrustTier,
};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Error)]
pub enum SeamError {
    #[error("adapter error: {0}")]
    Adapter(String),
    #[error("decision provider error: {0}")]
    Decision(String),
    #[error("decision provider rate limited: {0}")]
    RateLimit(String),
    #[error("llm provider error: {0}")]
    Llm(String),
    #[error("cancelled")]
    Cancelled,
    #[error("timeout after {0}ms")]
    Timeout(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DegradedReason {
    Timeout,
    RateLimit,
    CircuitOpen,
    ProviderError,
    ProviderRefusal,
    VisionUnsupported,
}

#[derive(Debug, Clone)]
pub enum LogitBias {
    Scalar(f64),
    PerOption(HashMap<String, f64>),
}

#[derive(Debug, Clone)]
pub struct DecisionEvalInput {
    pub context: DecisionContext,
    pub questions: Vec<DecisionQuestion>,
    pub logit_biases: HashMap<String, LogitBias>,
    pub deadline: Option<Duration>,
    pub cancel: CancellationToken,
}

#[derive(Debug, Clone)]
pub struct DecisionEvalOutput {
    pub answers: HashMap<String, DecisionAnswer>,
    pub latency_ms: u64,
    pub provider_used: String,
    pub degraded_reason: Option<DegradedReason>,
}

/// Seam 1: Thin Platform Gateway (`LocalSim` / `QQ NapCat` / `Telegram` / `Discord`).
#[async_trait]
pub trait AdapterSeam: Send + Sync {
    fn platform(&self) -> &str;
    async fn send(&self, action: OutboundAction) -> Result<Option<String>, SeamError>;
    async fn set_typing(&self, _channel_id: &str, _duration: Duration) -> Result<(), SeamError> {
        Ok(())
    }
    fn parse_inbound(&self, raw: serde_json::Value) -> Result<InboundEvent, SeamError>;
}

/// Seam 2: Provider-Agnostic Batched Multimodal System 1 Decision Layer.
#[async_trait]
pub trait DecisionSeam: Send + Sync {
    fn provider_id(&self) -> &str;
    fn capabilities(&self) -> &DecisionCapabilities;
    async fn evaluate(&self, input: DecisionEvalInput) -> Result<DecisionEvalOutput, SeamError>;
}

#[derive(Debug, Clone)]
pub struct GenerateTextInput {
    pub tier: LlmTier,
    pub prompt: FourZonePrompt,
    pub max_tokens: u32,
    /// Optional multimodal image attachments (used when `tier == LlmTier::Vision`).
    pub media: Vec<DecisionMediaPart>,
    pub cancel: CancellationToken,
}

#[derive(Debug, Clone)]
pub struct GenerateTextOutput {
    pub text: String,
    pub usage: TokenUsage,
}

/// Provider-neutral tool schema exposed to System 2 `run_tool_loop`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters_schema: serde_json::Value,
}

/// Execution provenance passed to every sandboxed System 0 tool call.
#[derive(Debug, Clone)]
pub struct ToolCallContext {
    pub active_scope: ActiveScope,
    pub channel_id: String,
    pub trigger_event_id: String,
    pub requester_id: String,
    pub effective_tier: TrustTier,
}

/// System-0-sandboxed tool executor injected into `LlmSeam::run_tool_loop`.
#[async_trait]
pub trait ToolExecutor: Send + Sync {
    fn definitions(&self, effective_tier: TrustTier) -> Vec<ToolSpec>;

    async fn execute(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        ctx: &ToolCallContext,
        cancel: CancellationToken,
    ) -> Result<String, String>;
}

#[derive(Clone)]
pub struct ToolLoopInput {
    pub active_scope: ActiveScope,
    pub channel_id: String,
    pub trigger_event_id: String,
    pub requester_id: String,
    pub effective_tier: TrustTier,
    pub system_prompt: String,
    pub goal: String,
    pub max_steps: usize,
    pub max_tokens: u32,
    pub executor: Arc<dyn ToolExecutor>,
    pub cancel: CancellationToken,
}

#[derive(Debug, Clone)]
pub struct ToolLoopOutput {
    pub text: String,
    pub steps_used: usize,
    pub tools_called: Vec<String>,
    pub usage: TokenUsage,
}

/// Seam 3: System 2 Generation & Sandboxed Slow-Brain Tool Loop.
#[async_trait]
pub trait LlmSeam: Send + Sync {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError>;

    async fn run_tool_loop(&self, _input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
        Err(SeamError::Llm(
            "run_tool_loop not implemented for this provider".to_string(),
        ))
    }
}
