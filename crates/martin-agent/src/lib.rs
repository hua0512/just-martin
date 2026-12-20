//! # `martin-agent` — Universal Reactive Agent Loop, Context Pipeline & Reversible Plugin Host
//!
//! Combines the cleanest runtime patterns from `pi-agent-core` and DeepSeek DSH (`Cordis`)
//! in idiomatic, capability-safe Rust:
//! - [`loop_runner::AgentLoopRunner`]: Single universal multi-step tool loop written once over
//!   [`martin_ai::ModelRouter`] with pessimistic side-effect failover fencing.
//! - [`control::RunController`] & [`control::RunHandle`]: Mid-run `steer()`, `follow_up()`, and `abort()`.
//! - [`context::ContextPipeline`]: Explicit `ContextTransform` stages followed by `LlmLowering` (`convert_to_llm`).
//! - [`event::EventBus`] & [`event::AgentEvent`]: Reactive lifecycle event stream (`subscribe()` + zero-drop taps).
//! - [`plugin::PluginHost`]: Topologically ordered, type-safe plugin registry with LIFO reversible [`martin_kernel::EffectScope`]s.

pub mod context;
pub mod control;
pub mod event;
pub mod loop_runner;
pub mod plugin;

pub use context::{
    ContextEnvelope, ContextError, ContextPipeline, ContextTransform, IdentityModelLowering,
    LlmLowering,
};
pub use control::{RunController, RunHandle};
pub use event::{AgentEvent, AuditOutcome, EventBus, EventRecorder};
pub use loop_runner::{
    AgentLoopOutput, AgentLoopRequest, AgentLoopRunner, AgentToolContext, AgentToolExecutor,
    ApprovalResumeDecision, LoopCheckpoint, LoopExit, LoopResumeState, PendingApprovalPause,
    PendingToolCall, strip_inline_base64_from_messages,
};
pub use plugin::{
    AuditDecision, OutboundAuditor, Plugin, PluginContext, PluginError, PluginHost,
    PluginHostBuilder, ServiceContainer,
};
