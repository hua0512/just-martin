pub mod adapters;
pub mod cognition;
pub mod config;
pub mod core;
pub mod decision;
pub mod emotion;
pub mod eval;
pub mod harness;
pub mod memory;
pub mod persona;
pub mod runtime;
pub mod skills;
pub mod stickers;

/// Initializes the default `tracing_subscriber` formatter using `RUST_LOG` (defaulting to `info`).
/// Safe to call multiple times (uses `try_init` instead of panicking).
pub fn init_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .try_init();
}
