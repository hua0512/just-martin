use crate::core::types::{
    ActiveScope, AttachmentRef, DecisionAnswer, DecisionCapabilities, DecisionContext,
    DecisionMediaPart, DecisionQuestion, FourZonePrompt, GroupAnnouncement, GroupRosterMember,
    InboundEvent, LlmTier, OutboundAction, TokenUsage, TrustTier,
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

/// Receipt returned by `AdapterSeam::send_with_receipt`, carrying both the platform
/// `message_id` and any freshly minted platform asset handle (e.g. Telegram `file_id` after
/// multipart upload fallback) so `StickerEngine` can backfill `sticker_bank.platform_ref`.
#[derive(Debug, Clone, Default)]
pub struct SendReceipt {
    pub message_id: Option<String>,
    pub new_platform_ref: Option<String>,
    /// Set when an adapter had to transcode/fallback to a different media method (e.g. Telegram
    /// `sendSticker -> sendPhoto` on `STICKER_PNG_DIMENSIONS`) so `sticker_bank.media_kind` stays
    /// synchronized with `new_platform_ref` and avoids repeated HTTP 400 fallback loops.
    pub new_media_kind: Option<String>,
}

/// Seam 1: Thin Platform Gateway (`LocalSim` / `QQ NapCat` / `Telegram` / `Discord`).
#[async_trait]
pub trait AdapterSeam: Send + Sync {
    fn platform(&self) -> &str;
    async fn send(&self, action: OutboundAction) -> Result<Option<String>, SeamError>;
    async fn send_with_receipt(&self, action: OutboundAction) -> Result<SendReceipt, SeamError> {
        let message_id = self.send(action).await?;
        Ok(SendReceipt {
            message_id,
            new_platform_ref: None,
            new_media_kind: None,
        })
    }
    async fn set_typing(&self, _channel_id: &str, _duration: Duration) -> Result<(), SeamError> {
        Ok(())
    }
    /// Whether `emoji` can be shown as a reaction as is, without a substitute.
    fn supports_reaction(&self, _emoji: &str) -> bool {
        true
    }
    /// Returns true when this platform supports in-place progressive message editing for long
    /// `private/*` DMs (`Telegram` / `Discord` / `WebChat`; strictly `false` on QQ/OneBot).
    fn supports_streaming_edit(&self) -> bool {
        false
    }
    /// Edits a previously sent text message in-place (used strictly for debounced `private/*` DM
    /// streaming updates on platforms where `supports_streaming_edit() == true`).
    async fn edit_message(
        &self,
        _channel_id: &str,
        _message_id: &str,
        _new_text: &str,
    ) -> Result<(), SeamError> {
        Err(SeamError::Adapter(format!(
            "edit_message not supported on platform `{}`",
            self.platform()
        )))
    }
    async fn fetch_group_roster(
        &self,
        _channel_id: &str,
    ) -> Result<Vec<GroupRosterMember>, SeamError> {
        Err(SeamError::Adapter(format!(
            "fetch_group_roster not supported on platform `{}`",
            self.platform()
        )))
    }
    async fn fetch_group_announcements(
        &self,
        _channel_id: &str,
    ) -> Result<Vec<GroupAnnouncement>, SeamError> {
        Err(SeamError::Adapter(format!(
            "fetch_group_announcements not supported on platform `{}`",
            self.platform()
        )))
    }
    /// On-demand sandboxed attachment byte download (RFC-0004 Pillar 3B).
    /// Implementations MUST enforce `max_bytes`, IP-pinned Anti-SSRF (for HTTP CDNs), zero secret
    /// URL leaks (e.g. Telegram `getFile`), and NEVER read arbitrary host `file://` or local paths.
    async fn fetch_attachment_bytes(
        &self,
        _attachment: &AttachmentRef,
        _max_bytes: usize,
        _cancel: CancellationToken,
    ) -> Result<Option<(Option<String>, Vec<u8>)>, SeamError> {
        Ok(None)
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

/// Search depth requested for a `web_search` tool execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchDepth {
    #[default]
    Basic,
    Advanced,
}

/// Execution provenance passed to every sandboxed System 0 tool call.
#[derive(Debug, Clone)]
pub struct ToolCallContext {
    pub active_scope: ActiveScope,
    pub channel_id: String,
    pub trigger_event_id: String,
    /// All contributing burst event IDs (so `schedule_reminder` inherits recall cancellation for every message in the burst).
    pub source_event_ids: Vec<String>,
    pub requester_id: String,
    pub effective_tier: TrustTier,
    pub search_depth: SearchDepth,
}

/// System-0-sandboxed tool executor injected into `LlmSeam::run_tool_loop`.
#[async_trait]
pub trait ToolExecutor: Send + Sync {
    fn definitions(&self, effective_tier: TrustTier) -> Vec<ToolSpec>;

    /// Dynamically classifies a tool call BEFORE execution (expanding meta-tools like `mcp_invoke`
    /// against pinned MCP mutability/schema metadata) for CaMeL taint & SinkEnvelope enforcement.
    fn classify_call(
        &self,
        tool_name: &str,
        arguments: &serde_json::Value,
        _ctx: &ToolCallContext,
    ) -> martin_kernel::ToolCallClassification {
        martin_kernel::ToolCallClassification::read_only(
            tool_name,
            arguments.clone(),
            martin_kernel::TaintFlags::CLEAN,
        )
    }

    /// Outbound canary/secret/PII audit over `ExternalSideEffect` arguments before autonomous execution.
    fn audit_external_args(
        &self,
        _classification: &martin_kernel::ToolCallClassification,
        _ctx: &ToolCallContext,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Optional post-execution taint refinement inspected from tool output (e.g. non-Owner `memory_recall`).
    fn extra_observation_taint(
        &self,
        _tool_name: &str,
        _output: &str,
    ) -> martin_kernel::TaintFlags {
        martin_kernel::TaintFlags::CLEAN
    }

    async fn execute(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        ctx: &ToolCallContext,
        cancel: CancellationToken,
    ) -> Result<String, String>;

    /// Executes a tool with the live parent CaMeL [`martin_kernel::TaintFlags`] from
    /// `martin_agent::AgentLoopRunner` (used by `spawn_subagent` to propagate parent taint into children).
    async fn execute_with_taint(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        ctx: &ToolCallContext,
        _current_taint: martin_kernel::TaintFlags,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        self.execute(tool_name, arguments, ctx, cancel).await
    }

    /// Returns any `SKILL.md` slugs lazily loaded via `load_skill` during this task execution.
    fn loaded_skills(&self) -> Vec<String> {
        Vec::new()
    }

    /// True once a side-effecting tool (e.g. `schedule_reminder` or mutating MCP call) has committed
    /// or been pessimistically dispatched in this execution.
    fn has_committed_side_effects(&self) -> bool {
        false
    }

    /// Human-readable receipts of committed side-effecting tool calls (used by `SlowWorker` to inform
    /// the user deterministically instead of ghosting when a subsequent synthesis step fails).
    fn committed_receipts(&self) -> Vec<String> {
        Vec::new()
    }
}

#[derive(Clone)]
pub struct ToolLoopInput {
    /// Capability role (`LlmTier::FastTools` for lightweight 1–3 step tools vs `LlmTier::Strong` for deep planning).
    pub tier: LlmTier,
    pub active_scope: ActiveScope,
    pub channel_id: String,
    pub trigger_event_id: String,
    /// All contributing burst event IDs for recall-safe child tool provenance.
    pub source_event_ids: Vec<String>,
    pub requester_id: String,
    pub effective_tier: TrustTier,
    pub search_depth: SearchDepth,
    pub system_prompt: String,
    pub goal: String,
    /// Optional pre-lowered 4-Zone messages (used by opt-in `dmDirectToolsEnabled` single-pass DM loops).
    pub initial_messages: Option<Vec<martin_ai::ModelMessage>>,
    /// Optional System-0 verified image attachments (`data:image/...;base64,...`) attached to the initial goal.
    pub media: Vec<DecisionMediaPart>,
    pub max_steps: usize,
    pub max_tokens: u32,
    pub executor: Arc<dyn ToolExecutor>,
    /// Optional duplex `RunController` enabling mid-flight `steer()` / `follow_up()` / `abort()`.
    pub controller: Option<martin_agent::RunController>,
    /// Pre-loop monotone CaMeL taint flags seeded by System 0 before step 1.
    pub initial_taint: martin_kernel::TaintFlags,
    /// Immutable pre-committed SinkEnvelope extracted before step 1 from clean Owner prompt/config.
    pub sink_envelope: martin_kernel::SinkEnvelope,
    /// Optional System 0 [`martin_kernel::ScopeCap`] minted by the live [`ScopeFirewall`].
    /// When provided, `AgentLoopRunner` binds this unforgeable capability directly instead of
    /// minting from a default authority.
    pub scope_cap: Option<martin_kernel::ScopeCap>,
    /// Optional saved checkpoint + Owner decision to resume a paused CaMeL approval run.
    pub resume_state: Option<martin_agent::LoopResumeState>,
    pub cancel: CancellationToken,
}

#[derive(Debug, Clone)]
pub struct ToolLoopOutput {
    pub text: String,
    pub steps_used: usize,
    pub tools_called: Vec<String>,
    pub usage: TokenUsage,
    pub final_taint: martin_kernel::TaintFlags,
    pub pending_approval: Option<Box<martin_agent::PendingApprovalPause>>,
}

/// Seam 3: System 2 Generation & Sandboxed Slow-Brain Tool Loop.
#[async_trait]
pub trait LlmSeam: Send + Sync {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError>;

    /// Optional incremental streaming text generation (used by WebChat SSE and DM progressive edits).
    /// Providers without native streaming inherit a safe fallback that emits the full completed text.
    async fn stream_text(
        &self,
        input: GenerateTextInput,
        delta_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<GenerateTextOutput, SeamError> {
        let out = self.generate_text(input).await?;
        if !out.text.is_empty() {
            let _ = delta_tx.send(out.text.clone());
        }
        Ok(out)
    }

    async fn run_tool_loop(&self, _input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
        Err(SeamError::Llm(
            "run_tool_loop not implemented for this provider".to_string(),
        ))
    }
}

/// Input payload for `AsrSeam` speech-to-text providers.
#[derive(Debug, Clone)]
pub struct AsrInput {
    pub bytes: Vec<u8>,
    pub filename: String,
    pub mime_type: String,
    pub language_hint: Option<String>,
    /// Optional context keywords / jargon hints (supported by `gpt-transcribe` & multimodal audio LLMs).
    pub prompt_hint: Option<String>,
    pub cancel: CancellationToken,
}

/// Output produced by an `AsrSeam` provider.
#[derive(Debug, Clone)]
pub struct AsrOutput {
    pub transcript: String,
    /// Optional compact paralinguistic / tone tag from multimodal audio models (e.g. `"笑着/语速快"`).
    pub tone_hint: Option<String>,
    pub provider_used: String,
}

impl AsrOutput {
    /// Renders transcript (optionally prefixed with tone hint) for `AttachmentRef::summary`.
    pub fn render_summary(&self) -> String {
        match self
            .tone_hint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(tone) => format!("[语气:{tone}] {}", self.transcript.trim()),
            None => self.transcript.trim().to_string(),
        }
    }
}

/// Seam 4a: Pluggable Automatic Speech Recognition (ASR) provider (`gpt-transcribe` / Groq Whisper /
/// Qwen3-ASR / Qwen3-Omni / Gemini Audio / local SenseVoice proxy) with fail-soft fallback chains.
#[async_trait]
pub trait AsrSeam: Send + Sync {
    fn provider_id(&self) -> &str;
    async fn transcribe(&self, input: AsrInput) -> Result<AsrOutput, String>;
}

/// Optional search topic hint (maps natively to Tavily `topic` and SearXNG `categories`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchTopic {
    #[default]
    General,
    News,
}

impl SearchTopic {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::General => "general",
            Self::News => "news",
        }
    }

    pub fn parse_opt(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("news") => Self::News,
            _ => Self::General,
        }
    }
}

/// Optional recency filter for web search (maps natively to Tavily `time_range`, Brave `freshness`, SearXNG `time_range`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchTimeRange {
    Day,
    Week,
    Month,
    Year,
}

impl SearchTimeRange {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Day => "day",
            Self::Week => "week",
            Self::Month => "month",
            Self::Year => "year",
        }
    }

    pub fn brave_freshness(self) -> &'static str {
        match self {
            Self::Day => "pd",
            Self::Week => "pw",
            Self::Month => "pm",
            Self::Year => "py",
        }
    }

    pub fn parse_opt(raw: Option<&str>) -> Option<Self> {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("day" | "d" | "24h" | "today") => Some(Self::Day),
            Some("week" | "w" | "7d") => Some(Self::Week),
            Some("month" | "m" | "30d") => Some(Self::Month),
            Some("year" | "y") => Some(Self::Year),
            _ => None,
        }
    }
}

/// Input payload for `SearchSeam` external web-search providers.
#[derive(Debug, Clone)]
pub struct SearchInput {
    pub query: String,
    pub max_results: usize,
    pub depth: SearchDepth,
    pub topic: SearchTopic,
    pub time_range: Option<SearchTimeRange>,
    pub cancel: CancellationToken,
}

#[derive(Debug, Clone)]
pub struct SearchResultItem {
    pub title: String,
    pub url: String,
    pub snippet: String,
    pub published_date: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SearchOutput {
    pub provider_used: String,
    pub items: Vec<SearchResultItem>,
    /// Optional synthesized answer from search-grounded agent APIs (e.g. Perplexity Agent / Brave Answers).
    pub synthesized_answer: Option<String>,
}

/// Seam 4b: Pluggable Web Search provider (`SearXNG` / `Tavily` / `Brave` / `Perplexity Agent`)
/// with multi-provider failover chains.
#[async_trait]
pub trait SearchSeam: Send + Sync {
    fn provider_id(&self) -> &str;
    async fn search(&self, input: SearchInput) -> Result<SearchOutput, String>;
}

/// Embedding task intent so asymmetric models (e.g. `Qwen3-Embedding`, `BGE-M3`) can attach
/// distinct `queryPrefix` / `documentPrefix` instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingPurpose {
    Document,
    Query,
}

/// Stable metadata describing an embedding backend and its scoring/storage parameters.
#[derive(Debug, Clone)]
pub struct EmbeddingConfigMeta {
    /// Stable model/dimension/prefix fingerprint (`"{profile_id}:{model}:{dims}:{prefix_hash}"`).
    /// Vectors stored in SQLite are tagged with this fingerprint so model swaps auto-rebuild cleanly.
    pub model_fingerprint: String,
    /// Per-profile cosine similarity floor; vector candidates below this are discarded BEFORE RRF fusion.
    pub min_cosine: f32,
    /// Hard vector dimension ceiling (clamped to `64..=1536`, applying MRL truncation when needed).
    pub max_dims: usize,
    /// Optional document instruction prefix prepended on `EmbeddingPurpose::Document`.
    pub document_prefix: Option<String>,
    /// Optional query instruction prefix prepended on `EmbeddingPurpose::Query`.
    pub query_prefix: Option<String>,
}

/// Normalized embedding batch returned by an `EmbeddingSeam` implementation.
#[derive(Debug, Clone)]
pub struct EmbeddingOutput {
    pub provider_used: String,
    pub model_fingerprint: String,
    pub min_cosine: f32,
    /// L2-normalized unit `f32` vectors (one per input text, all finite, length `64..=1536`).
    pub vectors: Vec<Vec<f32>>,
}

/// Seam 5: Optional Pluggable Text Embedding provider (`/v1/embeddings`: `Qwen3-Embedding` on local
/// Ollama/vLLM, DashScope `text-embedding-v4`, `BGE-M3`, OpenAI `text-embedding-3-small`) for
/// Stage B hybrid wiki recall. Strictly fail-soft: unconfigured or failing embeddings fall back to
/// pure local SQLite FTS5 with zero impact on Stage 0.3 latency.
#[async_trait]
pub trait EmbeddingSeam: Send + Sync {
    fn provider_id(&self) -> &str;
    fn meta(&self) -> &EmbeddingConfigMeta;
    /// Returns the currently active backend's fingerprint (differs from `meta()` only while a
    /// fallback router's primary circuit breaker is open).
    fn active_model_fingerprint(&self) -> String {
        self.meta().model_fingerprint.clone()
    }
    async fn embed(
        &self,
        texts: &[String],
        purpose: EmbeddingPurpose,
        timeout: Duration,
        cancel: CancellationToken,
    ) -> Result<EmbeddingOutput, String>;
}

/// Request payload for optional Text-to-Speech synthesis (`TtsSeam`, RFC-0005 §4.4).
#[derive(Debug, Clone)]
pub struct TtsRequest {
    pub scope: ActiveScope,
    pub text: String,
    pub voice: Option<String>,
    /// Desired wire format (`"opus"` / `"ogg"` default; `"mp3"` or `"silk"` when requested).
    pub format: String,
    pub timeout: Duration,
    pub cancel: CancellationToken,
}

/// Synthesized audio payload returned by `TtsSeam`.
#[derive(Debug, Clone)]
pub struct TtsOutput {
    pub provider_used: String,
    pub audio_bytes: Vec<u8>,
    pub mime_type: String,
    pub file_ext: String,
    pub duration_secs: Option<u32>,
}

/// Seam 7: Opt-in Pluggable Text-to-Speech (`roles.tts`: `openai-tts`, `elevenlabs`, `gpt-sovits`;
/// default OFF). Keeps core Rust binary pure while enabling natural voice replies on Telegram,
/// Discord, and (via optional external SILK v3 seam) QQ OneBot v11.
#[async_trait]
pub trait TtsSeam: Send + Sync {
    fn provider_id(&self) -> &str;
    async fn synthesize(&self, req: TtsRequest) -> Result<TtsOutput, SeamError>;
}

/// Network isolation level for [`SandboxSeam::exec`] (RFC-0005 §5.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxNetworkPolicy {
    /// Default air-gapped compute (`--network=none`), safe for untrusted group CSV/chart tasks.
    #[default]
    None,
    /// Controlled bridge egress (`--network=bridge`), restricted strictly to Owner DM + CaMeL gate.
    Bridge,
}

/// Command execution request for [`SandboxSeam`].
#[derive(Debug, Clone)]
pub struct SandboxExecRequest {
    pub scope: ActiveScope,
    pub command: String,
    pub stdin: Option<String>,
    pub timeout: Duration,
    pub network: SandboxNetworkPolicy,
    pub cancel: CancellationToken,
}

/// Bounded command execution output returned by [`SandboxSeam::exec`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SandboxExecOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub duration_ms: u64,
    pub timed_out: bool,
}

/// Seam 8: Opt-in Pluggable Isolated Compute (`SandboxSeam`, RFC-0005 §5.1; disabled by default).
/// Implemented by zero-container Remote Cloud APIs (E2B / Daytona) or hardened Local Docker
/// (`--read-only --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=64 --memory=256m --cpus=1 --network=none`).
#[async_trait]
pub trait SandboxSeam: Send + Sync {
    fn backend_id(&self) -> &str;

    async fn exec(&self, req: SandboxExecRequest) -> Result<SandboxExecOutput, SeamError>;

    async fn read_file(
        &self,
        scope: &ActiveScope,
        rel_path: &str,
        max_bytes: usize,
        cancel: CancellationToken,
    ) -> Result<Vec<u8>, SeamError>;

    async fn write_file(
        &self,
        scope: &ActiveScope,
        rel_path: &str,
        bytes: &[u8],
        cancel: CancellationToken,
    ) -> Result<(), SeamError>;

    async fn export_artifact(
        &self,
        scope: &ActiveScope,
        rel_path: &str,
        max_bytes: usize,
        cancel: CancellationToken,
    ) -> Result<Vec<u8>, SeamError>;
}
