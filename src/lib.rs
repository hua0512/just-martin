//! # Just-Martin — Social-Native AI Agent Harness
//!
//! Modular, capability-safe Rust agent harness for multi-party group chats and 1-on-1 private DMs.
//!
//! ## Workspace Architecture ([RFC-0003](https://github.com/huacnlee/just-martin))
//! - **[`martin_kernel`]** (*System 0 Microkernel*): filesystem-safe [`ActiveScope`] grammar,
//!   unforgeable [`ScopeCap`] / [`ReadCap`] / [`WriteCap`] Information Flow Control capabilities,
//!   reversible [`EffectScope`] daemon lifecycles, and modular [`MigrationRegistry`].
//! - **[`martin_ai`]** (*Model & Streaming Layer*): single-turn [`martin_ai::ChatModel`] (`complete` + SSE `stream`),
//!   explicit [`martin_ai::CacheControl::Ephemeral`] KV-cache breakpoints, and [`martin_ai::ModelRouter`].
//! - **[`martin_agent`]** (*Reactive Agent Runtime & Plugin Host*): single universal
//!   [`martin_agent::AgentLoopRunner`], mid-run `steer()` / `follow_up()` / `abort()` controllers,
//!   `ContextTransform -> LlmLowering` context pipeline, [`martin_agent::EventBus`], and topological [`martin_agent::PluginHost`].
//! - **`just_martin`** (*Social Harness Facade*): [`Harness::builder()`], [`SessionHandle`],
//!   built-in social [`plugins`] (`PersonaPlugin`, `StickerPlugin`, `McpPlugin`, `OutboundGuardPlugin`),
//!   and multi-platform [`adapters`] (`Telegram`, `OneBot v11`, `Discord`, `LocalSim`).
//!
//! ## Quick Start
//! ```
//! use just_martin::prelude::*;
//!
//! # tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
//! let harness = Harness::builder()
//!     .ephemeral()
//!     .offline_mock()
//!     .plugin(PersonaPlugin::default())
//!     .build()
//!     .await
//!     .unwrap();
//!
//! let scope = ActiveScope::private("local-sim", "owner").unwrap();
//! let turn = harness
//!     .session(scope)
//!     .send_text("owner", "Owner", TrustTier::Owner, "你好！")
//!     .await
//!     .unwrap();
//! assert!(turn.outbound.is_some());
//! harness.shutdown().await;
//! # });
//! ```

pub use martin_agent as agent;
pub use martin_ai as ai;
pub use martin_kernel as kernel;

pub mod adapters;
pub mod api;
pub mod bootstrap;
pub mod cognition;
pub mod config;
pub mod core;
pub mod decision;
pub mod emotion;
pub mod eval;
pub mod harness;
pub mod memory;
pub mod persona;
pub mod plugins;
pub mod prelude;
pub mod runtime;
pub mod skills;
pub mod stickers;
pub mod telemetry;
#[cfg(feature = "webui")]
pub mod webui;

pub use api::{Harness, HarnessBuilder, HarnessError, SessionHandle, StorageMode};
pub use bootstrap::ModelSuite;
pub use core::types::{ActiveScope, MemoryScope, TrustTier};

/// Initializes the default `tracing_subscriber` formatter using `RUST_LOG` (defaulting to `info`).
/// Safe to call multiple times (uses `try_init` instead of panicking).
pub fn init_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .try_init();
}
