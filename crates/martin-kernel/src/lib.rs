//! # `martin-kernel` — System 0 Security Microkernel
//!
//! Provides the non-pluggable security and lifecycle foundation of the Just-Martin harness:
//! - [`scope`]: Filesystem-safe conversation and memory scope grammar (`ActiveScope`, `MemoryScope`, `TrustTier`).
//! - [`cap`]: Compile-time unforgeable capability tokens (`ScopeCap`, `ReadCap`, `WriteCap`) enforcing
//!   cross-scope Information Flow Control (IFC) and channel privilege ceilings.
//! - [`effect`]: Reversible plugin/daemon lifecycle management (`EffectScope`), unwinding background
//!   tasks and cleanup callbacks in deterministic LIFO order.
//! - [`migration`]: Modular per-plugin SQLite schema migration registry (`MigrationRegistry`).
//!
//! ## Example
//! ```
//! use martin_kernel::{ActiveScope, MemoryScope, ScopeAuthority, TrustTier};
//! use std::collections::HashMap;
//!
//! let mut owners = HashMap::new();
//! owners.insert("telegram".to_string(), vec!["42".to_string()]);
//! let authority = ScopeAuthority::new(owners, HashMap::new());
//!
//! // Even an Owner speaking in a public group is clamped to `TrustTier::Trusted`
//! // and cannot mint a `WriteCap` for `MemoryScope::SelfPublic`.
//! let group = ActiveScope::group("telegram", "rust_chat").unwrap();
//! let cap = authority.authorize(group.clone(), "42", TrustTier::Owner);
//! assert_eq!(cap.effective_tier(), TrustTier::Trusted);
//! assert!(cap.authorize_read(&MemoryScope::SelfPublic).is_ok());
//! assert!(cap.authorize_write(&MemoryScope::SelfPublic).is_err());
//! ```

pub mod cap;
pub mod effect;
pub mod migration;
pub mod scope;
pub mod taint;

pub use cap::{ReadCap, ScopeAuthority, ScopeCap, SecurityError, WriteCap};
pub use effect::EffectScope;
pub use migration::{MigrationError, MigrationRegistry, SqlMigration};
pub use scope::{ActiveScope, MemoryScope, ScopeError, TrustTier, is_safe_segment};
pub use taint::{
    CamelGateDecision, SinkEnvelope, TaintFlags, ToolCallClassification, ToolEffectClass,
    canonical_json_string, compute_canonical_binding_sha256, evaluate_camel_gate,
    extract_destination_sinks,
};
