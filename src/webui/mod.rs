//! Embedded Single-Binary WebUI Console Plugin (`"social.webui"`, RFC-0004 Pillar 2).
//!
//! - Compiled into the single `just-martin` binary under the default-enabled `webui` Cargo feature.
//! - Runtime HTTP listening is **OFF by default** unless explicitly opted in via `serve --webui`,
//!   `just-martin dashboard`, or `JUST_MARTIN_WEBUI_ENABLED=1`.
//! - Binds `127.0.0.1:8787` by default; refuses any non-loopback bind unless BOTH
//!   `allow_remote = true` AND `token.len() >= 32`.
//! - Runs as a reversible [`martin_agent::Plugin`] whose Axum HTTP server executes inside
//!   `ctx.effects().spawn_daemon("webui.http", ...)` and shuts down cleanly on `Harness::shutdown()`.

pub mod auth;
pub mod routes;
pub mod webhooks;

use crate::bootstrap::{DEFAULT_PERSONA, env_non_empty};
use crate::memory::read_pool::WebReadPool;
use crate::persona::PersonaRegistry;
use crate::plugins::KernelServices;
use crate::webui::auth::{WebAuthState, generate_random_hex_token_64};
use crate::webui::routes::WebAppState;
use async_trait::async_trait;
use martin_agent::{Plugin, PluginContext, PluginError};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

pub const DEFAULT_WEBUI_BIND: &str = "127.0.0.1:8787";
pub const MIN_REMOTE_TOKEN_LEN: usize = 32;

/// Configuration for [`WebConsolePlugin`].
#[derive(Debug, Clone)]
pub struct WebUiConfig {
    pub bind_addr: SocketAddr,
    /// Optional master access token. When `None` on loopback bind, a random 64-hex one-time token
    /// is generated at startup and printed once to stderr.
    pub token: Option<String>,
    /// Must be explicitly `true` alongside a `>= 32`-char token to bind non-loopback addresses.
    pub allow_remote: bool,
    /// Optional additional hostnames accepted in `Host` / `Origin` headers when `allow_remote = true`.
    pub extra_allowed_hosts: Vec<String>,
    /// Enables `/api/v1/admin/*` operator mutations (Gate labelling, Reminder cancel, Scope Mask JSON).
    pub allow_mutations: bool,
    /// Display badge shown in UI header (e.g., `"live"`, `"shadow"`, `"dashboard"`).
    pub mode_label: String,
    /// Prints the resolved bind URL (and one-time token if auto-generated) to stderr at startup.
    pub print_banner: bool,
}

impl Default for WebUiConfig {
    fn default() -> Self {
        Self {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8787),
            token: None,
            allow_remote: false,
            extra_allowed_hosts: Vec::new(),
            allow_mutations: true,
            mode_label: "live".to_string(),
            print_banner: true,
        }
    }
}

impl WebUiConfig {
    /// Builds [`WebUiConfig`] from environment variables (`JUST_MARTIN_WEBUI_*`), applying optional
    /// CLI bind override and mode label.
    pub fn from_env(cli_bind: Option<&str>, mode_label: impl Into<String>) -> Result<Self, String> {
        let bind_raw = cli_bind
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| env_non_empty("JUST_MARTIN_WEBUI_BIND"))
            .unwrap_or_else(|| DEFAULT_WEBUI_BIND.to_string());
        let bind_addr: SocketAddr = bind_raw
            .parse()
            .map_err(|e| format!("invalid WebUI bind address `{bind_raw}`: {e}"))?;

        let token = env_non_empty("JUST_MARTIN_WEBUI_TOKEN");
        let allow_remote = env_flag_true("JUST_MARTIN_WEBUI_ALLOW_REMOTE");
        let allow_mutations = !env_flag_true("JUST_MARTIN_WEBUI_READONLY");
        let extra_allowed_hosts = env_non_empty("JUST_MARTIN_WEBUI_ALLOWED_HOSTS")
            .map(|csv| {
                csv.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();

        Ok(Self {
            bind_addr,
            token,
            allow_remote,
            extra_allowed_hosts,
            allow_mutations,
            mode_label: mode_label.into(),
            print_banner: true,
        })
    }

    /// Validates bind security invariants and resolves the active master token.
    /// Returns `(resolved_token, was_auto_generated)`.
    pub fn validate_and_resolve_token(&self) -> Result<(String, bool), String> {
        let is_loopback = self.bind_addr.ip().is_loopback();
        if !is_loopback {
            if !self.allow_remote {
                return Err(format!(
                    "refusing to bind WebUI on non-loopback address `{}` without JUST_MARTIN_WEBUI_ALLOW_REMOTE=1",
                    self.bind_addr
                ));
            }
            let tok = self.token.as_deref().map(str::trim).unwrap_or("");
            if tok.len() < MIN_REMOTE_TOKEN_LEN {
                return Err(format!(
                    "refusing non-loopback WebUI bind on `{}`: JUST_MARTIN_WEBUI_TOKEN must be at least {MIN_REMOTE_TOKEN_LEN} characters",
                    self.bind_addr
                ));
            }
            return Ok((tok.to_string(), false));
        }
        match self
            .token
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
        {
            Some(tok) => Ok((tok.to_string(), false)),
            None => Ok((generate_random_hex_token_64(), true)),
        }
    }
}

fn env_flag_true(name: &str) -> bool {
    env_non_empty(name)
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

/// Service provided by [`WebConsolePlugin`] after binding its TCP listener so callers & tests
/// can inspect the actual OS-assigned bound [`SocketAddr`] (e.g. when binding port `0`).
#[derive(Debug, Clone)]
pub struct WebUiServerHandle {
    pub bound_addr: SocketAddr,
    pub allow_mutations: bool,
    pub mode_label: String,
    pub token_was_generated: bool,
}

impl WebUiServerHandle {
    pub fn base_url(&self) -> String {
        format!("http://{}", self.bound_addr)
    }
}

/// Reversible embedded WebUI Console Plugin (`"social.webui"`).
#[derive(Debug, Clone)]
pub struct WebConsolePlugin {
    config: WebUiConfig,
}

impl WebConsolePlugin {
    pub fn new(config: WebUiConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &WebUiConfig {
        &self.config
    }
}

#[async_trait]
impl Plugin for WebConsolePlugin {
    fn id(&self) -> &'static str {
        "social.webui"
    }

    fn dependencies(&self) -> &'static [&'static str] {
        &[]
    }

    async fn install(&self, ctx: &mut PluginContext<'_>) -> Result<(), PluginError> {
        let kernel = ctx
            .service::<KernelServices>()
            .ok_or_else(|| PluginError::InstallFailed {
                plugin: self.id(),
                message: "missing `KernelServices` in PluginContext".to_string(),
            })?;

        let (resolved_token, was_generated) =
            self.config
                .validate_and_resolve_token()
                .map_err(|message| PluginError::InstallFailed {
                    plugin: self.id(),
                    message,
                })?;

        let read_pool = Arc::new(WebReadPool::open(Arc::clone(&kernel.memory)).map_err(|e| {
            PluginError::InstallFailed {
                plugin: self.id(),
                message: format!("failed to open isolated WebReadPool: {e}"),
            }
        })?);

        let persona = ctx.service::<PersonaRegistry>().unwrap_or_else(|| {
            let dir = env_non_empty("PERSONA_DIR").unwrap_or_else(|| "data/persona".to_string());
            Arc::new(PersonaRegistry::load_or_fallback(&dir, DEFAULT_PERSONA))
        });

        let listener = TcpListener::bind(self.config.bind_addr)
            .await
            .map_err(|e| PluginError::InstallFailed {
                plugin: self.id(),
                message: format!(
                    "failed to bind WebUI listener on {}: {e}",
                    self.config.bind_addr
                ),
            })?;
        let bound_addr = listener
            .local_addr()
            .map_err(|e| PluginError::InstallFailed {
                plugin: self.id(),
                message: format!("failed to resolve WebUI local_addr: {e}"),
            })?;

        let auth = Arc::new(WebAuthState::new(
            &resolved_token,
            bound_addr,
            self.config.allow_remote,
            self.config.allow_mutations,
            &self.config.extra_allowed_hosts,
        ));
        let webui_shutdown = CancellationToken::new();
        let app_state = Arc::new(WebAppState {
            auth,
            read_pool,
            memory: Arc::clone(&kernel.memory),
            telemetry: Arc::clone(&kernel.telemetry),
            persona,
            events: ctx.events().clone(),
            quirks_config: kernel.quirks_config.clone(),
            role_router: kernel.role_router.clone(),
            limits: kernel.limits.clone(),
            telemetry_config: kernel.telemetry_config.clone(),
            mode_label: self.config.mode_label.clone(),
            shutdown: webui_shutdown.clone(),
            engine_slot: Arc::clone(&kernel.engine_slot),
            reloader_slot: Arc::clone(&kernel.reloader_slot),
        });
        let webhook_ingress = load_webhook_ingress_from_env(Arc::clone(&kernel.memory));
        let router = crate::webui::routes::build_router_with_webhooks(app_state, webhook_ingress);

        if self.config.print_banner {
            eprintln!(
                "[webui] Console listening on http://{bound_addr} (mode={}, mutations={})",
                self.config.mode_label,
                if self.config.allow_mutations {
                    "enabled"
                } else {
                    "read-only"
                }
            );
            if was_generated {
                eprintln!(
                    "[webui] One-time loopback access token (paste in Login modal; never put in URL): {resolved_token}"
                );
            }
        }

        ctx.provide_service(WebUiServerHandle {
            bound_addr,
            allow_mutations: self.config.allow_mutations,
            mode_label: self.config.mode_label.clone(),
            token_was_generated: was_generated,
        });

        ctx.effects()
            .spawn_daemon("webui.http", move |cancel: CancellationToken| async move {
                let service = router.into_make_service_with_connect_info::<SocketAddr>();
                if let Err(err) = axum::serve(listener, service)
                    .with_graceful_shutdown(async move {
                        cancel.cancelled().await;
                        webui_shutdown.cancel();
                    })
                    .await
                {
                    tracing::warn!(error = %err, "WebUI HTTP server exited with error");
                }
            });

        Ok(())
    }
}

fn load_webhook_ingress_from_env(
    memory: Arc<crate::memory::store::ScopedMemoryStore>,
) -> Option<Arc<webhooks::WebhookIngressState>> {
    let raw = env_non_empty("JUST_MARTIN_WEBHOOKS_JSON")?;
    #[derive(serde::Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct EnvHookEntry {
        hook_id: String,
        secret: String,
        target_scope: String,
        target_channel_id: String,
        #[serde(default)]
        prompt_prefix: Option<String>,
    }
    let parsed: Vec<EnvHookEntry> = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "failed to parse JUST_MARTIN_WEBHOOKS_JSON; webhook ingress disabled");
            return None;
        }
    };
    let mut endpoints = Vec::new();
    for item in parsed {
        if item.hook_id.trim().is_empty() || item.secret.trim().len() < 16 {
            continue;
        }
        if let Ok(scope) = crate::core::types::ActiveScope::try_from(item.target_scope) {
            endpoints.push(webhooks::WebhookEndpointConfig {
                hook_id: item.hook_id.trim().to_string(),
                secret: item.secret,
                target_scope: scope,
                target_channel_id: item.target_channel_id,
                prompt_prefix: item.prompt_prefix,
            });
        }
    }
    if endpoints.is_empty() {
        return None;
    }
    let policy = match env_non_empty("JUST_MARTIN_WEBHOOK_ALLOWED_HOSTS") {
        Some(csv) => webhooks::WebhookIngressPolicy::with_allowed_hosts(
            csv.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
        ),
        None => webhooks::WebhookIngressPolicy::default(),
    };
    Some(Arc::new(webhooks::WebhookIngressState::new(
        memory, policy, endpoints,
    )))
}
