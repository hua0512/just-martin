//! # `martin-ai` — Unified Multi-Provider Model & Streaming SDK
//!
//! Pure, domain-agnostic Rust LLM layer (inspired by `pi-ai`):
//! - **Single-turn model seam ([`ChatModel`])**: supports both `complete` and incremental SSE `stream`
//!   without embedding agent loops or social-chat prompt structures.
//! - **Explicit KV-cache breakpoints ([`CacheControl::Ephemeral`])**: attaches cache hints directly to
//!   [`SystemBlock`]s, [`ContentBlock`]s, and tool results.
//! - **Multi-provider capability routing ([`ModelRouter`])**: declarative primary + fallback chains per
//!   [`CapabilityRole`] (`Fast`, `FastTools`, `Strong`, `Vision`, `Dreaming`).
//!
//! ## Example
//! ```
//! use martin_ai::{ChatModel, ChatRequest, ChatResponse, MockChatModel, ModelMessage, collect_stream};
//!
//! # tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
//! let model = MockChatModel::from_responses(
//!     "mock-fast",
//!     [ChatResponse::from_text("mock-fast", "Hello from martin-ai!")],
//! );
//! let stream = model
//!     .stream(ChatRequest::new(vec![ModelMessage::user_text("hi")], 128))
//!     .await
//!     .unwrap();
//! let response = collect_stream(stream).await.unwrap();
//! assert_eq!(response.text(), "Hello from martin-ai!");
//! # });
//! ```

pub mod anthropic;
pub mod message;
pub mod model;
pub mod openai;
pub mod router;
pub mod stream;

pub use anthropic::{AnthropicChatModel, AnthropicModelConfig, build_anthropic_payload};
pub use message::{
    CacheControl, ContentBlock, MediaSource, ModelMessage, ModelUsage, StopReason, SystemBlock,
    ToolDefinition,
};
pub use model::{AiError, ChatModel, ChatRequest, ChatResponse, MockChatModel, ToolChoice};
pub use openai::{OpenAiChatModel, OpenAiModelConfig, build_openai_payload};
pub use router::{CapabilityRole, ModelRouteEntry, ModelRouter};
pub use stream::{
    ModelStream, SseFrame, SseParser, StreamEvent, collect_stream, response_to_stream,
};
