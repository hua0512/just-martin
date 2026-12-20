//! Curated public prelude for embedding and extending `just-martin`.
//!
//! ```
//! use just_martin::prelude::*;
//! ```

pub use crate::api::{Harness, HarnessBuilder, HarnessError, SessionHandle, StorageMode};
pub use crate::bootstrap::{DEFAULT_PERSONA, ModelSuite};
pub use crate::cognition::TurnOutcome;
pub use crate::config::ContentLimits;
pub use crate::core::seams::{
    AdapterSeam, AsrSeam, DecisionSeam, EmbeddingSeam, LlmSeam, SearchSeam, ToolExecutor,
};
pub use crate::core::types::{
    ActiveScope, EventFrame, GateAction, InboundEvent, InboundEventKind, LlmTier, MemoryScope,
    OutboundAction, ScopeError, TrustTier,
};
pub use crate::harness::firewall::ScopeFirewall;
pub use crate::plugins::{McpPlugin, OutboundGuardPlugin, PersonaPlugin, StickerPlugin};
pub use crate::runtime::{LiveAdapter, ProactiveConfig, RuntimeConfig, RuntimeHandle};
pub use crate::telemetry::{CallAttribution, LlmUsageRecord, TelemetrySink};
#[cfg(feature = "webui")]
pub use crate::webui::{WebConsolePlugin, WebUiConfig};

pub use martin_agent::{
    AgentEvent, AgentLoopOutput, AgentLoopRequest, AgentLoopRunner, AgentToolContext,
    AgentToolExecutor, AuditDecision, AuditOutcome, ContextEnvelope, ContextPipeline,
    ContextTransform, EventBus, EventRecorder, LlmLowering, OutboundAuditor, Plugin, PluginContext,
    PluginError, PluginHost, RunController, RunHandle,
};
pub use martin_ai::{
    AiError, AnthropicChatModel, AnthropicModelConfig, CacheControl, CapabilityRole, ChatModel,
    ChatRequest, ChatResponse, ContentBlock, MediaSource, MockChatModel, ModelMessage,
    ModelRouteEntry, ModelRouter, ModelStream, ModelUsage, OpenAiChatModel, OpenAiModelConfig,
    StopReason, StreamEvent, SystemBlock, ToolDefinition,
};
pub use martin_kernel::{
    EffectScope, MigrationRegistry, ReadCap, ScopeAuthority, ScopeCap, SecurityError, SqlMigration,
    WriteCap,
};
